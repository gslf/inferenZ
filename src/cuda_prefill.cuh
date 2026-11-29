// Reproduce the 256-column int8 prefill quantizer in quant.c. Each warp
// accumulates one 16x16 tile with INT8 tensor cores; each K block has its
// own two FP32 scales, applied in the same order as the CPU GEMM.
#include <mma.h>
using namespace nvcuda;

struct Prefill {
    signed char *q;
    float *scales, *out, *host;
    int tokens, rows, cols;
};

__global__ void prefill_q8(const unsigned char *weights, const __half *scales,
                           const signed char *x, const float *xs, int n, int rows, int cols, float *out) {
    constexpr int K = INZ_KB, G = K/64, T = 32;
    // Keep the base of every 16-wide WMMA operand 256-bit aligned, including
    // odd K tiles. Each matrix load spans one compact row-/column-major tile.
    __shared__ __align__(32) signed char wtile[K/16][16][16], xtile[K/16][T][16];
    __shared__ __align__(32) int dots[T][16];
    __shared__ float ws[16];
    __shared__ int factors[16][G];
    int row0 = blockIdx.x*16, tok0 = blockIdx.y*T;
    int id = threadIdx.x, warp = id/32;
    int blocks = (cols+K-1)/K;
    float accum[8] = {};
    for (int b = 0; b < blocks; b++) {
        int k0 = b*K, len = min(K, cols-k0);
        if (id < 16) {
            float m = 0.0f;
            float d[G];
            for (int g = 0; g < G; g++) {
                d[g] = row0+id < rows && g*64 < len ? __half2float(scales[(size_t)(row0+id)*(cols/64)+b*G+g]) : 0;
                m = fmaxf(m,fabsf(d[g]));
            }
            float s = (m*127.0f)/127.0f;
            ws[id] = s;
            float inv = s > 0 ? 512.0f/s : 0;
            for (int g = 0; g < G; g++) factors[id][g] = __float2int_rn(d[g]*inv);
        }
        __syncthreads();
        for (int i = id; i < 16*K; i += 64) {
            int r = i/K, k = i%K, v = 0;
            if (row0+r < rows && k < len) {
                int q = (int)weights[(size_t)(row0+r)*cols + k0+k]-128;
                v = max(-128,min(127,(q*factors[r][k/64]+256)>>9));
            }
            wtile[k/16][r][k%16] = (signed char)v;
        }
        for (int i = id; i < T*K; i += 64) {
            int t = i/K, k = i%K;
            xtile[k/16][t][k%16] = tok0+t < n && k < len ? x[(size_t)(tok0+t)*cols+k0+k] : 0;
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator,16,16,16,int> dot;
        wmma::fill_fragment(dot,0);
        for (int k = 0; k < len; k += 16) {
            wmma::fragment<wmma::matrix_a,16,16,16,signed char,wmma::row_major> a;
            wmma::fragment<wmma::matrix_b,16,16,16,signed char,wmma::col_major> v;
            wmma::load_matrix_sync(a,&wtile[k/16][0][0],16);
            wmma::load_matrix_sync(v,&xtile[k/16][warp*16][0],16);
            wmma::mma_sync(dot,a,v,dot);
        }
        wmma::store_matrix_sync(&dots[warp*16][0],dot,16,wmma::mem_col_major);
        __syncthreads();
        for (int i=id, j=0; i<T*16; i+=64,j++) {
            int t=i/16, r=i%16;
            if (tok0+t<n) accum[j] = fmaf((float)dots[t][r],ws[r]*xs[(size_t)(tok0+t)*blocks+b],accum[j]);
        }
        __syncthreads();
    }
    for (int i=id, j=0; i<T*16; i+=64,j++) {
        int t=tok0+i/16, r=row0+i%16;
        if (t<n && r<rows) out[(size_t)t*rows+r] = accum[j];
    }
}

EXPORT void inz_cuda_gemm_destroy(void *ctx) {
    Prefill *p = (Prefill *)ctx;
    if (!p) return;
    cudaFree(p->q); cudaFree(p->scales); cudaFree(p->out);
    if (p->host) cudaFreeHost(p->host);
    free(p);
}

EXPORT void *inz_cuda_gemm_create(int tokens, int rows, int cols) {
    Prefill *p = (Prefill *)calloc(1,sizeof(*p));
    if (!p) return nullptr;
    p->tokens=tokens; p->rows=rows; p->cols=cols;
    size_t outputs = (size_t)tokens*rows*sizeof(float);
    if (cudaMalloc(&p->q,(size_t)tokens*cols)!=cudaSuccess ||
        cudaMalloc(&p->scales,sizeof(float)*tokens*((cols+INZ_KB-1)/INZ_KB))!=cudaSuccess ||
        cudaMalloc(&p->out,outputs)!=cudaSuccess || cudaMallocHost(&p->host,outputs)!=cudaSuccess) {
        inz_cuda_gemm_destroy(p);
        return nullptr;
    }
    return p;
}

EXPORT int inz_cuda_gemm_compute(void *ctx, void *matrix, const int8_t *q, const float *s, int n, float *out) {
    Prefill *p = (Prefill *)ctx;
    Head *h = (Head *)matrix;
    if (h->type != INZ_T_Q8G || n<1 || n>p->tokens || h->rows>p->rows || h->cols>p->cols) return 0;
    int nb = (h->cols+INZ_KB-1)/INZ_KB;
    if (cudaMemcpyAsync(p->q,q,(size_t)n*h->cols,cudaMemcpyHostToDevice,h->stream)!=cudaSuccess ||
        cudaMemcpyAsync(p->scales,s,sizeof(float)*n*nb,cudaMemcpyHostToDevice,h->stream)!=cudaSuccess) return 0;
    prefill_q8<<<dim3((h->rows+15)/16,(n+31)/32),64,0,h->stream>>>((const unsigned char *)h->w,
            h->d,p->q,p->scales,n,h->rows,h->cols,p->out);
    size_t bytes = sizeof(float)*(size_t)n*h->rows;
    if (cudaGetLastError()!=cudaSuccess || cudaMemcpyAsync(p->host,p->out,bytes,cudaMemcpyDeviceToHost,h->stream)!=cudaSuccess ||
        cudaStreamSynchronize(h->stream)!=cudaSuccess) return 0;
    memcpy(out,p->host,bytes);
    return 1;
}
