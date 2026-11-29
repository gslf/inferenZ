#include "cuda_head.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

constexpr int MAX_CANDIDATES = 2048;

struct Head {
    int type, rows, cols, device;
    bool vnni;
    unsigned char *staging;
    float *result;
    int32_t *ids;
    size_t input_bytes;
    void *w, *x;
    __half *d;
    float *s, *y;
    unsigned char *lut;
    cudaStream_t stream;
};

// Match the CPU row kernel's accumulation order, including F32's second
// accumulator and the eight-lane horizontal reduction.
template<class T>
__global__ void floating_head(const T *w, const float *x, float *y, int rows, int cols) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (row >= rows) return;
    x += (size_t)blockIdx.y * cols;
    y += (size_t)blockIdx.y * rows;
    int lane = threadIdx.x & 7;
    const T *weights = w + (size_t)row * cols;
    constexpr int step = sizeof(T) == sizeof(float) ? 16 : 8;
    int end = cols / step * step;
    float sum = 0, high = 0;
    for (int k = lane; k < end; k += step) {
        sum = fmaf((float)weights[k], x[k], sum);
        if (step == 16) high = fmaf((float)weights[k + 8], x[k + 8], high);
    }
    if (step == 16) sum += high;
    unsigned mask = __activemask();
    for (int offset = 4; offset; offset /= 2) sum += __shfl_down_sync(mask, sum, offset, 8);
    if (!lane) {
        for (int k = end; k < cols; k++) sum = fmaf((float)weights[k], x[k], sum);
        y[row] = sum;
    }
}

// Eight lanes mirror the eight AVX accumulator lanes of a CPU row. Match
// the order of its FP32 FMAs, bias correction and horizontal reduction.
template<bool q4, bool vnni>
__device__ void quant_row(const uint32_t *w, const __half *d, const unsigned char *lut,
                          const int *x, const float *s, const float *bsum, float *y, int row, int ng) {
    int lane = threadIdx.x & 7;
    float sum = 0, bias = 0;
    for (int g = 0; g < ng; g++) {
        size_t group = (size_t)row * ng + g;
        int x0 = x[g * 16 + lane], x1 = x[g * 16 + 8 + lane];
        int dot;
        if (q4) {
            uint32_t codes = w[group * 8 + lane];
            uint32_t lo = 0, hi = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned byte = codes >> (8*i);
                lo |= (uint32_t)lut[byte & 15] << (8*i);
                hi |= (uint32_t)lut[(byte >> 4) & 15] << (8*i);
            }
            dot = __dp4a((int)hi, x1, __dp4a((int)lo, x0, 0));
        } else {
            int lo = (int)(w[group * 16 + lane] ^ 0x80808080u);
            int hi = (int)(w[group * 16 + 8 + lane] ^ 0x80808080u);
            dot = __dp4a(hi, x1, __dp4a(lo, x0, 0));
            if (vnni) dot += 128 * __dp4a(0x01010101, x1, __dp4a(0x01010101, x0, 0));
        }
        float scale = __half2float(d[group]);
        sum = fmaf((float)dot, scale * s[g], sum);
        if (q4) {
            if (g < (ng & ~7) && (g & 7) == lane) bias = fmaf(scale, bsum[g], bias);
        } else if (vnni && lane == 0) bias = fmaf(scale, bsum[g], bias);
    }
    unsigned mask = __activemask();
    for (int offset = 4; offset; offset /= 2) {
        sum += __shfl_down_sync(mask, sum, offset, 8);
        if (q4) bias += __shfl_down_sync(mask, bias, offset, 8);
    }
    if (!lane) {
        if (q4) for (int g = ng & ~7; g < ng; g++)
            bias = fmaf(__half2float(d[(size_t)row * ng + g]), bsum[g], bias);
        y[row] = sum - (q4 ? 64.f : 128.f) * bias;
    }
}

template<bool q4, bool vnni>
__global__ void quant_head(const uint32_t *w, const __half *d, const unsigned char *lut,
                           const int *x, const float *s, const float *bsum, float *y, int rows, int ng) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (row >= rows) return;
    size_t offset = (size_t)blockIdx.y * (ng * 16 + 2 * ng);
    quant_row<q4,vnni>(w, d, lut, x + offset, s + offset, bsum + offset, y + (size_t)blockIdx.y * rows, row, ng);
}

EXPORT void inz_cuda_destroy(void *ctx) {
    Head *h = (Head *)ctx;
    if (!h) return;
    cudaSetDevice(h->device);
    if (h->stream) cudaStreamSynchronize(h->stream);
    cudaFree(h->ids);
    cudaFree(h->w); cudaFree(h->d); cudaFree(h->lut);
    cudaFree(h->x); if (h->staging) cudaFreeHost(h->staging);
    if (h->result) cudaFreeHost(h->result); cudaFree(h->y);
    if (h->stream) cudaStreamDestroy(h->stream);
    free(h);
}

EXPORT void *inz_cuda_create(int type, int rows, int cols, const void *weights, const uint16_t *scales,
                              const uint8_t *lut, int vnni, char *message, int cap) {
    Head *h = (Head *)calloc(1, sizeof(Head));
    if (!h) return nullptr;
    h->type = type; h->rows = rows; h->cols = cols; h->vnni = vnni != 0;
    bool quant = type == INZ_T_Q4L || type == INZ_T_Q8G;
    size_t elements = (size_t)rows * cols;
    size_t weights_size = type == INZ_T_F16 ? elements * 2 : type == INZ_T_F32 ? elements * 4 :
                          type == INZ_T_Q4L ? elements / 2 : elements;
    size_t input_bytes = quant ? cols + 2 * (cols / 64) * sizeof(float) : cols * sizeof(float);
    h->input_bytes = input_bytes;
    size_t available, total;
    size_t needed = weights_size + INZ_GPU_BATCH * (input_bytes + (size_t)rows * sizeof(float));
    if (quant) needed += elements / 64 * sizeof(__half) + 16;
    if (type == INZ_T_F16) needed += MAX_CANDIDATES * sizeof(int32_t);
    cudaDeviceProp prop;
    cudaError_t status = cudaGetDevice(&h->device);
    #define TRY(call) do { status = (call); if (status != cudaSuccess) goto fail; } while (0)
    if (status != cudaSuccess) goto fail;
    TRY(cudaGetDeviceProperties(&prop, h->device));
    if (prop.major * 10 + prop.minor < 75) { status = cudaErrorInvalidDeviceFunction; goto fail; }
    TRY(cudaMemGetInfo(&available, &total));
    if (needed > available) { status = cudaErrorMemoryAllocation; goto fail; }
    TRY(cudaStreamCreateWithFlags(&h->stream, cudaStreamNonBlocking));
    TRY(cudaMalloc(&h->w, weights_size));
    TRY(cudaMemcpy(h->w, weights, weights_size, cudaMemcpyHostToDevice));
    if (type == INZ_T_F16) TRY(cudaMalloc(&h->ids, MAX_CANDIDATES * sizeof(int32_t)));
    TRY(cudaMalloc(&h->x, INZ_GPU_BATCH * input_bytes));
    TRY(cudaMallocHost(&h->staging, INZ_GPU_BATCH * input_bytes));
    TRY(cudaMalloc(&h->y, (size_t)INZ_GPU_BATCH * rows * sizeof(float)));
    TRY(cudaMallocHost(&h->result, (size_t)INZ_GPU_BATCH * rows * sizeof(float)));
    if (quant) {
        size_t bytes = elements / 64 * sizeof(__half);
        TRY(cudaMalloc(&h->d, bytes));
        TRY(cudaMemcpy(h->d, scales, bytes, cudaMemcpyHostToDevice));
        h->s = (float *)((unsigned char *)h->x + cols);
        if (type == INZ_T_Q4L) {
            TRY(cudaMalloc(&h->lut, 16));
            TRY(cudaMemcpy(h->lut, lut, 16, cudaMemcpyHostToDevice));
        }
    }
    TRY(cudaDeviceSynchronize());
    snprintf(message, cap, "%s", prop.name);
    return h;
fail:
    snprintf(message, cap, "%s", cudaGetErrorString(status));
    inz_cuda_destroy(h);
    return nullptr;
}

EXPORT int inz_cuda_submit(void *ctx, const inz_gpu_input *inputs, int n) {
    Head *h = (Head *)ctx;
    if (n < 1 || n > INZ_GPU_BATCH || cudaSetDevice(h->device) != cudaSuccess) return 0;
    bool quant = inputs[0].scales != nullptr;
    for (int t = 0; t < n; t++) {
        unsigned char *dst = h->staging + t * h->input_bytes;
        size_t bytes = quant ? h->cols : h->cols * sizeof(float);
        memcpy(dst, inputs[t].x, bytes);
        if (quant) {
            size_t sb = h->cols / 64 * sizeof(float);
            memcpy(dst + bytes, inputs[t].scales, sb);
            memcpy(dst + bytes + sb, inputs[t].bsum, sb);
        }
    }
    if (cudaMemcpyAsync(h->x, h->staging, n * h->input_bytes, cudaMemcpyHostToDevice, h->stream) != cudaSuccess) return 0;
    dim3 grid((h->rows + 15) / 16, n);
    if (quant) {
        int ng = h->cols / 64;
        #define QUANT_ARGS (uint32_t *)h->w,h->d,h->lut,(int *)h->x,h->s,h->s+ng,h->y,h->rows,ng
        if (h->type == INZ_T_Q4L) quant_head<true,false><<<grid,128,0,h->stream>>>(QUANT_ARGS);
        else if (h->vnni) quant_head<false,true><<<grid,128,0,h->stream>>>(QUANT_ARGS);
        else quant_head<false,false><<<grid,128,0,h->stream>>>(QUANT_ARGS);
    } else if (h->type == INZ_T_F16)
        floating_head<<<grid,128,0,h->stream>>>((__half *)h->w,(float *)h->x,h->y,h->rows,h->cols);
    else
        floating_head<<<grid,128,0,h->stream>>>((float *)h->w,(float *)h->x,h->y,h->rows,h->cols);
    return cudaGetLastError() == cudaSuccess &&
           cudaMemcpyAsync(h->result, h->y, (size_t)n * h->rows * sizeof(float),
                           cudaMemcpyDeviceToHost, h->stream) == cudaSuccess;
}

EXPORT int inz_cuda_finish(void *ctx, float *y, int stride, int n) {
    Head *h = (Head *)ctx;
    if (cudaStreamSynchronize(h->stream) != cudaSuccess) return 0;
    if (stride == h->rows) memcpy(y, h->result, (size_t)n * h->rows * sizeof(float));
    else for (int t = 0; t < n; t++)
        memcpy(y + (size_t)t * stride, h->result + (size_t)t * h->rows, h->rows * sizeof(float));
    return 1;
}

// Sixteen consecutive weights use the same two eight-lane FP32 accumulators
// as dot_f16 in the CPU candidate scorer. Only selected scores cross PCIe.
__global__ void gather_half(const __half *w, const float *x, const int32_t *ids, int cols, int count, float *out) {
    int candidate = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (candidate >= count) return;
    int lane = threadIdx.x & 7;
    const __half *row = w + (size_t)ids[candidate] * cols;
    float lo = 0, hi = 0;
    for (int k = lane; k < cols; k += 16) {
        lo = fmaf(__half2float(row[k]), x[k], lo);
        hi = fmaf(__half2float(row[k + 8]), x[k + 8], hi);
    }
    float sum = lo + hi;
    unsigned mask = __activemask();
    for (int offset = 4; offset; offset /= 2) sum += __shfl_down_sync(mask, sum, offset, 8);
    if (!lane) out[candidate] = sum;
}

EXPORT int inz_cuda_gather(void *ctx, const float *x, const int32_t *ids, int count, float *out) {
    Head *h = (Head *)ctx;
    if (!h->ids || h->cols % 16 || count < 1 || count > MAX_CANDIDATES || count > h->rows ||
        cudaSetDevice(h->device) != cudaSuccess) return 0;
    if (cudaMemcpyAsync(h->x, x, h->cols * sizeof(float), cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
        cudaMemcpyAsync(h->ids, ids, count * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream) != cudaSuccess) return 0;
    gather_half<<<(count + 15) / 16, 128, 0, h->stream>>>((__half *)h->w, (float *)h->x, h->ids, h->cols, count, h->y);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(h->result, h->y, count * sizeof(float), cudaMemcpyDeviceToHost, h->stream) != cudaSuccess ||
        cudaStreamSynchronize(h->stream) != cudaSuccess) return 0;
    memcpy(out, h->result, count * sizeof(float));
    return 1;
}

#include "cuda_experts.cuh"
#include "cuda_prefill.cuh"

// All workspaces and supported layer weights are resident before this call.
// Load kernel code as well: a lazy first launch can otherwise need more VRAM.
EXPORT int inz_cuda_moe_reserve(void *ctx, int max_slots) {
    ExpertBatch *b = (ExpertBatch *)ctx;
    const void *kernels[] = {
        (const void *)prepare_experts<false>, (const void *)prepare_experts<true>,
        (const void *)project_experts<false>, (const void *)project_experts<true>,
        (const void *)prepare_mixer<false>, (const void *)prepare_mixer<true>,
        (const void *)project_mixer<false>, (const void *)project_mixer<true>,
        (const void *)mix_streams, (const void *)prefill_q8,
        (const void *)quant_head<true,false>, (const void *)quant_head<false,false>,
        (const void *)quant_head<false,true>, (const void *)floating_head<float>,
        (const void *)floating_head<__half>, (const void *)gather_half
    };
    cudaFuncAttributes attributes;
    for (const void *kernel : kernels)
        if (cudaFuncGetAttributes(&attributes, kernel) != cudaSuccess) return 0;

    size_t avail, total;
    if (cudaMemGetInfo(&avail, &total) != cudaSuccess) return 0;
    int slots = (int)std::min((size_t)max_slots, avail / b->blob);
    // The driver's estimate can exceed the largest single allocation.
    // Keep the common case to one allocation and back off on actual OOM.
    int step = 1;
    while (slots > 0) {
        cudaError_t status = cudaMalloc(&b->weights, (size_t)slots * b->blob);
        if (status == cudaSuccess) return slots;
        if (status != cudaErrorMemoryAllocation) return 0;
        cudaGetLastError();
        if (slots == 1) break;
        slots = std::max(1, slots - step);
        step = std::min(64, step * 2);
    }
    return 0;
}
