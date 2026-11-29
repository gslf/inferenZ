// Optional CUDA module ABI. All buffers are caller-owned except the opaque device context.
#ifndef INZ_CUDA_HEAD_H
#define INZ_CUDA_HEAD_H
#include <stdint.h>
#include "quant.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef void *inz_gpu_create(int type, int rows, int cols, const void *weights,
                             const uint16_t *scales, const uint8_t *lut, int vnni, char *message, int cap);
enum { INZ_GPU_BATCH = 4 };
typedef struct { const void *x; const float *scales, *bsum; } inz_gpu_input;
typedef int inz_gpu_submit(void *ctx, const inz_gpu_input *inputs, int n);
typedef int inz_gpu_finish(void *ctx, float *y, int stride, int n);
typedef int inz_gpu_gather(void *ctx, const float *x, const int32_t *ids, int count, float *out);
enum { INZ_MOE_TOKENS = 512, INZ_MOE_ROUTES = 10 * INZ_MOE_TOKENS };
typedef struct inz_gpu_route { int slot, token, output; float weight; } inz_gpu_route;
typedef void *inz_moe_workspace(size_t blob, size_t down, int vnni);
typedef int inz_moe_reserve(void *ctx, int max_slots);
typedef int inz_mix_load(void *ctx, int id, const void *down, const void *up);
typedef int inz_mix_submit(void *ctx, int id, const float *xn, int n);
typedef int inz_moe_shared(void *ctx, int layer, const void *gu, const void *down);
typedef int inz_moe_upload(void *ctx, int slot, const void *blob);
typedef int inz_moe_submit(void *ctx, const inz_gpu_route *routes, int count, const float *x, int tokens);
typedef const float *inz_moe_finish(void *ctx);
typedef void *inz_gemm_create(int max_tokens, int max_rows, int max_cols);
typedef int inz_gemm_compute(void *context, void *matrix, const int8_t *q, const float *scales,
                             int n, float *out);
typedef void inz_gpu_destroy(void *ctx);
#ifdef __cplusplus
}
#endif
#endif
