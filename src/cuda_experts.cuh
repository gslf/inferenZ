// A routed batch shares one stream and one workspace for all active experts.
// Immutable Q4L blobs use the same offsets and quantization as the CPU cache.
#include "model.h"

struct ExpertBatch {
    unsigned char *weights, *shared_weights;
    unsigned char *mixers[2*(Q_N_LAYER+1)+2];
    size_t blob, down;
    bool vnni;
    cudaStream_t stream;
    float *gu, *out, *result;
    unsigned char *packet, *host, *act;
};

constexpr size_t shared_gu = sizeof(inz_qhdr) + (size_t)(2*Q_SHARED_FF)*Q_H*66/64;
constexpr size_t shared_bytes = shared_gu + sizeof(inz_qhdr) + (size_t)Q_H*Q_SHARED_FF*66/64;
static_assert(Q_SHARED_FF == Q_FF, "batched shared expert dimensions");

__device__ const inz_qhdr *expert_matrix(const unsigned char *weights, size_t stride, size_t offset,
                                         const unsigned char *shared_weights, int slot) {
    return (const inz_qhdr *)(slot >= 0 ? weights + (size_t)slot*stride + offset :
           shared_weights + (size_t)(-1-slot)*shared_bytes + (offset ? shared_gu : 0));
}

static inline size_t act_bytes(int cols) { return cols + (cols / 64) * 2 * sizeof(float); }

__device__ float signed_input(float x, unsigned i, unsigned seed) {
    unsigned h = (i + 1) * 0x9E3779B1u ^ seed;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return (h & 1) ? -x : x;
}

__device__ void quantize_block(float *tmp, int width, int rot, int cols, int col, unsigned char *vec) {
    int lane = threadIdx.x;
    for (int step = 1; step < rot; step *= 2) {
        if (lane < width && !(lane & step)) {
            float a = tmp[lane], b = tmp[lane + step];
            tmp[lane] = a + b; tmp[lane + step] = a - b;
        }
        __syncthreads();
    }
    float v = lane < width ? tmp[lane] : 0;
    __syncthreads();
    if (lane >= width) return;
    v *= (rot > 1 ? 1.0f / sqrtf((float)rot) : 1.0f);
    float maxval = fabsf(v);
    for (int hop = 16; hop; hop /= 2) maxval = fmaxf(maxval, __shfl_xor_sync(0xffffffffu, maxval, hop));
    if (!(lane & 31)) tmp[lane >> 5] = maxval;
    __syncthreads();
    float scale = fmaxf(tmp[(lane >> 6)*2], tmp[(lane >> 6)*2+1]) / 127.0f;
    int q = __float2int_rn(v * (scale > 0 ? 1.0f / scale : 0.0f));
    ((signed char *)vec)[col] = (signed char)q;
    int sum = q;
    for (int hop = 16; hop; hop /= 2) sum += __shfl_down_sync(0xffffffffu, sum, hop);
    __syncthreads();
    if (!(lane & 31)) tmp[lane >> 5] = (float)sum;
    __syncthreads();
    if (!(lane & 63)) {
        float *s = (float *)(vec + cols);
        s[col / 64] = scale;
        s[cols / 64 + col / 64] = scale * (tmp[lane >> 5] + tmp[(lane >> 5)+1]);
    }
}

template<bool down>
__global__ void prepare_experts(const unsigned char *weights, size_t stride, size_t offset,
                                const unsigned char *shared_weights, const inz_gpu_route *routes, const float *input, unsigned char *act) {
    constexpr int cols = down ? Q_FF : Q_H;
    int job = blockIdx.y;
    const inz_gpu_route route = routes[job];
    const inz_qhdr *h = expert_matrix(weights,stride,offset,shared_weights,route.slot);
    int rot = h->rot_block, width = rot > 64 ? rot : 64;
    int lane = threadIdx.x, base = blockIdx.x * width, col = base + lane;
    if (base >= cols) return;
    __shared__ float tmp[256];
    float v = 0;
    if (lane < width) {
        if (down) {
            const float *gu = input + (size_t)job * 2 * Q_FF;
            v = (gu[col] / (1.0f + (float)exp(-(double)gu[col]))) * gu[Q_FF + col];
        } else v = input[(size_t)route.token * Q_H + col];
        tmp[lane] = rot > 1 ? signed_input(v, col, h->rot_seed) : v;
    }
    __syncthreads();
    quantize_block(tmp,width,rot,cols,col,act + (size_t)job * (cols + 8*(cols/64)));
}

template<bool down>
__global__ void project_experts(const unsigned char *weights, size_t stride, size_t offset,
                                const unsigned char *shared_weights, bool vnni, const inz_gpu_route *routes, const unsigned char *act, float *out) {
    constexpr int cols = down ? Q_FF : Q_H, rows = down ? Q_H : 2 * Q_FF, ng = cols / 64;
    int job = blockIdx.y, row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    int slot = routes[job].slot;
    const inz_qhdr *h = expert_matrix(weights,stride,offset,shared_weights,slot);
    const unsigned char *w = (const unsigned char *)(h + 1);
    const __half *d = (const __half *)(w + (size_t)rows * cols / (slot < 0 ? 1 : 2));
    const unsigned char *vec = act + (size_t)job * (cols + 8 * ng);
    const float *s = (const float *)(vec + cols);
    float *y = out + (size_t)job * rows;
    if (slot >= 0) quant_row<true,false>((const uint32_t *)w,d,h->lut,(const int *)vec,s,s+ng,y,row,ng);
    else if (vnni) quant_row<false,true>((const uint32_t *)w,d,nullptr,(const int *)vec,s,s+ng,y,row,ng);
    else quant_row<false,false>((const uint32_t *)w,d,nullptr,(const int *)vec,s,s+ng,y,row,ng);
}

EXPORT void inz_cuda_moe_destroy(void *ctx) {
    ExpertBatch *b = (ExpertBatch *)ctx;
    if (!b) return;
    if (b->stream) cudaStreamSynchronize(b->stream);
    for (auto p : b->mixers) cudaFree(p);
    cudaFree(b->shared_weights); cudaFree(b->weights); cudaFree(b->packet); cudaFree(b->act); cudaFree(b->gu); cudaFree(b->out);
    if (b->host) cudaFreeHost(b->host);
    if (b->result) cudaFreeHost(b->result);
    if (b->stream) cudaStreamDestroy(b->stream);
    free(b);
}

constexpr size_t route_bytes = INZ_MOE_ROUTES * sizeof(inz_gpu_route);
constexpr size_t packet_bytes = route_bytes + INZ_MOE_TOKENS * Q_H * sizeof(float);

EXPORT void *inz_cuda_moe_workspace(size_t blob, size_t down, int vnni) {
    ExpertBatch *b = (ExpertBatch *)calloc(1, sizeof(*b));
    if (!b) return nullptr;
    b->blob = blob; b->down = down; b->vnni = vnni != 0;
    int device, major, minor;
    if (!blob || cudaGetDevice(&device)!=cudaSuccess ||
        cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device)!=cudaSuccess ||
        cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device)!=cudaSuccess ||
        major*10+minor<75) goto fail;
    if (cudaStreamCreateWithFlags(&b->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&b->packet, packet_bytes) != cudaSuccess || cudaMallocHost(&b->host, packet_bytes) != cudaSuccess ||
        cudaMalloc(&b->act, INZ_MOE_ROUTES * act_bytes(Q_H)) != cudaSuccess ||
        cudaMalloc(&b->gu, sizeof(float)*INZ_MOE_ROUTES*2*Q_FF) != cudaSuccess ||
        cudaMalloc(&b->out, sizeof(float)*INZ_MOE_ROUTES*Q_H) != cudaSuccess ||
        cudaMallocHost(&b->result, sizeof(float)*INZ_MOE_ROUTES*Q_H) != cudaSuccess) goto fail;
    return b;
fail:
    inz_cuda_moe_destroy(b);
    return nullptr;
}

EXPORT int inz_cuda_moe_shared(void *ctx, int layer, const void *gu, const void *dn) {
    ExpertBatch *b = (ExpertBatch *)ctx;
    if (!b->shared_weights && cudaMalloc(&b->shared_weights,(Q_N_LAYER+1)*shared_bytes) != cudaSuccess) return 0;
    unsigned char *dst = b->shared_weights + (size_t)layer * shared_bytes;
    return cudaMemcpy(dst,gu,shared_gu,cudaMemcpyHostToDevice)==cudaSuccess &&
           cudaMemcpy(dst+shared_gu,dn,shared_bytes-shared_gu,cudaMemcpyHostToDevice)==cudaSuccess;
}

EXPORT int inz_cuda_moe_upload(void *ctx, int slot, const void *blob) {
    ExpertBatch *b = (ExpertBatch *)ctx;
    return cudaMemcpy(b->weights + (size_t)slot*b->blob, blob, b->blob, cudaMemcpyHostToDevice) == cudaSuccess;
}

EXPORT int inz_cuda_moe_submit(void *ctx, const inz_gpu_route *routes, int count, const float *x, int n) {
    ExpertBatch *b = (ExpertBatch *)ctx;
    if (count < 1 || count > INZ_MOE_ROUTES || n < 1 || n > INZ_MOE_TOKENS) return 0;
    size_t meta = (size_t)count * sizeof(*routes), bytes = n * Q_H * sizeof(float);
    memcpy(b->host, routes, meta); memcpy(b->host + meta, x, bytes);
    if (cudaMemcpyAsync(b->packet, b->host, meta + bytes, cudaMemcpyHostToDevice, b->stream) != cudaSuccess) return 0;
    const inz_gpu_route *r = (const inz_gpu_route *)b->packet;
    prepare_experts<false><<<dim3(Q_H/64,count),256,0,b->stream>>>(b->weights,b->blob,0,b->shared_weights,r,(float *)(b->packet+meta),b->act);
    project_experts<false><<<dim3(2*Q_FF/16,count),128,0,b->stream>>>(b->weights,b->blob,0,b->shared_weights,b->vnni,r,b->act,b->gu);
    prepare_experts<true><<<dim3(Q_FF/64,count),256,0,b->stream>>>(b->weights,b->blob,b->down,b->shared_weights,r,b->gu,b->act);
    project_experts<true><<<dim3(Q_H/16,count),128,0,b->stream>>>(b->weights,b->blob,b->down,b->shared_weights,b->vnni,r,b->act,b->out);
    return cudaGetLastError() == cudaSuccess && cudaMemcpyAsync(b->result, b->out,
           sizeof(float)*count*Q_H, cudaMemcpyDeviceToHost, b->stream) == cudaSuccess;
}

EXPORT const float *inz_cuda_moe_finish(void *ctx) {
    ExpertBatch *b = (ExpertBatch *)ctx;
    return cudaStreamSynchronize(b->stream) == cudaSuccess ? b->result : nullptr;
}

// The model has two hyper-connection mixers per decoder layer. Keep their
// 320-wide bottleneck and four intermediate gates on the device.
constexpr size_t mixer_matrix = sizeof(inz_qhdr) + (size_t)Q_HCW*Q_HC_RANK*66/64;

template<bool up>
__global__ void prepare_mixer(const inz_qhdr *h, const float *x, unsigned char *act) {
    constexpr int cols = up ? Q_HC_RANK : Q_HCW;
    int t=blockIdx.y, rot=h->rot_block, width=max(64,rot), base=blockIdx.x*width;
    if (base>=cols) return;
    __shared__ float tmp[256];
    int lane=threadIdx.x, col=base+lane;
    if (lane<width) {
        float v=x[(size_t)t*cols+col];
        if (up) { v *= 0.25f; v /= 1.0f + (float)exp(-(double)v); }
        tmp[lane]=rot>1 ? signed_input(v,col,h->rot_seed) : v;
    }
    __syncthreads();
    quantize_block(tmp,width,rot,cols,col,act+(size_t)t*(cols+8*(cols/64)));
}

template<bool up>
__global__ void project_mixer(const inz_qhdr *h, bool vnni, const unsigned char *acts, float *y) {
    constexpr int cols = up ? Q_HC_RANK : Q_HCW, rows = up ? Q_HCW : Q_HC_RANK, ng = cols/64;
    int t=blockIdx.y, row=(blockIdx.x*blockDim.x+threadIdx.x)/8;
    const unsigned char *q=(const unsigned char *)(h+1), *vec=acts+(size_t)t*(cols+8*ng);
    const __half *d=(const __half *)(q+(size_t)rows*cols);
    const float *s=(const float *)(vec+cols);
    if (vnni) quant_row<false,true>((const uint32_t *)q,d,nullptr,(const int *)vec,s,s+ng,y+(size_t)t*rows,row,ng);
    else quant_row<false,false>((const uint32_t *)q,d,nullptr,(const int *)vec,s,s+ng,y+(size_t)t*rows,row,ng);
}

// Match exp256_ps, including its explicit FMA and power-of-two construction.
__device__ float mixer_sigmoid(float x) {
    x=fminf(88.3f,fmaxf(-87.3f,-x));
    float fx=nearbyintf(x*1.44269504088896341f);
    x=fmaf(-fx,0.693359375f,x);
    x=fmaf(-fx,-2.12194440e-4f,x);
    float z=x*x;
    float y=fmaf(1.9875691500e-4f,x,1.3981999507e-3f);
    y=fmaf(y,x,8.3334519073e-3f);
    y=fmaf(y,x,4.1665795894e-2f);
    y=fmaf(y,x,1.6666665459e-1f);
    y=fmaf(y,x,5.0000001201e-1f);
    y=fmaf(y,z,x)+1.0f;
    float expx=__fmul_rn(y,__int_as_float(((int)fx+127)<<23));
    return 1.0f/(1.0f+expx);
}

__global__ void mix_streams(const float *xn,const float *gates,float *out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x, t=blockIdx.y;
    if (k>=Q_H) return;
    float sum=0;
    for (int s=0; s<Q_HC; s++) {
        size_t i=(size_t)t*Q_HCW+s*Q_H+k;
        sum=fmaf(mixer_sigmoid(gates[i]),xn[i],sum);
    }
    out[(size_t)t*Q_H+k]=sum*.25f;
}

EXPORT int inz_cuda_mix_load(void *ctx, int id, const void *down, const void *up) {
    ExpertBatch *b=(ExpertBatch *)ctx;
    unsigned char *weights=nullptr;
    if (cudaMalloc(&weights,2*mixer_matrix)!=cudaSuccess) return 0;
    if (cudaMemcpy(weights,down,mixer_matrix,cudaMemcpyHostToDevice)!=cudaSuccess ||
        cudaMemcpy(weights+mixer_matrix,up,mixer_matrix,cudaMemcpyHostToDevice)!=cudaSuccess) {
        cudaFree(weights); return 0;
    }
    b->mixers[id]=weights;
    return 1;
}

EXPORT int inz_cuda_mix_submit(void *ctx,int id,const float *xn,int n) {
    ExpertBatch *b=(ExpertBatch *)ctx;
    if (n<1 || n>8 || !b->mixers[id]) return 0;
    const inz_qhdr *down=(const inz_qhdr *)b->mixers[id], *up=(const inz_qhdr *)(b->mixers[id]+mixer_matrix);
    size_t bytes=sizeof(float)*(size_t)n*Q_HCW;
    memcpy(b->host,xn,bytes);
    if (cudaMemcpyAsync(b->packet,b->host,bytes,cudaMemcpyHostToDevice,b->stream)!=cudaSuccess) return 0;
    prepare_mixer<false><<<dim3(Q_HCW/64,n),256,0,b->stream>>>(down,(const float *)b->packet,b->act);
    project_mixer<false><<<dim3(Q_HC_RANK/16,n),128,0,b->stream>>>(down,b->vnni,b->act,b->gu);
    prepare_mixer<true><<<dim3(Q_HC_RANK/64,n),256,0,b->stream>>>(up,b->gu,b->act);
    project_mixer<true><<<dim3(Q_HCW/16,n),128,0,b->stream>>>(up,b->vnni,b->act,b->out);
    mix_streams<<<dim3((Q_H+127)/128,n),128,0,b->stream>>>((const float *)b->packet,b->out,b->gu);
    return cudaGetLastError()==cudaSuccess &&
           cudaMemcpyAsync(b->result,b->gu,sizeof(float)*(size_t)n*Q_H,cudaMemcpyDeviceToHost,b->stream)==cudaSuccess;
}
