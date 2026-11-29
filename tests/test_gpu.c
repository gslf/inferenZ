#include <assert.h>
#include <math.h>
#include "../src/gpu.h"
#include "../src/util.h"

// Exercise odd M/N and the partial final K block of the CPU prefill quantizer.
static void test_prefill(gpu_head *g, const lin *matrix) {
    enum { N=35, K=320, R=37 };
    float x[N*K], cpu[N*R], out[N*R];
    for (int i=0; i<N*K; i++) x[i] = sinf(i*.0193f);
    inz_xq act;
    inz_xq_alloc(&act,N,K);
    inz_xq_quantize(&act,x,K,N,K,matrix->q.rot_block,matrix->q.rot_seed);
    uint8_t *tile = inz_aligned(64,inz_gemm_tilebuf_bytes(K));
    inz_gemm_rows(&matrix->q,&act,cpu,R,0,R,tile);
    gpu_prefill *p = gpu_prefill_open(g,N,R,K);
    assert(p && gpu_prefill_run(p,g,&act,out));
    assert(!memcmp(out,cpu,sizeof(out)));
    gpu_prefill_close(p);
    inz_aligned_free(tile);
    inz_xq_free(&act);
}

static void make_expert_matrix(void *data, int rows, int cols, int rot, uint32_t seed) {
    inz_qhdr *h = data;
    *h = (inz_qhdr){.magic=0x515A4E49u,.rows=rows,.cols=cols,.type=INZ_T_Q4L,.bits=4,.rot_seed=seed,.rot_block=rot};
    for (int i=0; i<16; i++) h->lut[i] = 4+8*i;
    uint8_t *q = (uint8_t *)(h+1);
    for (int i=0; i<rows*cols/2; i++) {
        seed = seed*1664525u+1013904223u;
        q[i] = seed>>24;
    }
    uint16_t *d = (uint16_t *)(q+(size_t)rows*cols/2);
    for (int i=0; i<rows*cols/64; i++) d[i] = inz_f32_to_f16((1+(i%13))*.0002f);
}

static void test_expert_batch(void) {
    inz_engine *e = inz_calloc(1,sizeof(*e));
    e->expert_type = INZ_T_Q4L;
    e->gu_bytes = inz_qmat_bytes(INZ_T_Q4L,2*Q_FF,Q_H);
    e->blob_bytes = e->gu_bytes + inz_qmat_bytes(INZ_T_Q4L,Q_H,Q_FF);
    gpu_expert_cache *g = gpu_experts_open(e,Q_TOPK);
    assert(g);
    uint8_t *blob = inz_aligned(64,e->blob_bytes);
    make_expert_matrix(blob,2*Q_FF,Q_H,256,15);
    make_expert_matrix(blob+e->gu_bytes,Q_H,Q_FF,128,152);
    gpu_expert_admit(g,3,blob,true);
    int slot = gpu_expert_slot(g,3);
    assert(slot>=0 && gpu_expert_slot(g,4)==-1);
    lin gu, dn;
    assert(q_bind_lin(&gu,INZ_T_Q4L,2*Q_FF,Q_H,blob));
    assert(q_bind_lin(&dn,INZ_T_Q4L,Q_H,Q_FF,blob+e->gu_bytes));
    enum { N=5 };
    inz_gpu_route routes[N];
    float x[N][Q_H], tmp[2*Q_FF], cpu[Q_H];
    inz_act act;
    inz_act_alloc(&act,Q_H);
    for (int t=0; t<N; t++) {
        routes[t]=(inz_gpu_route){slot,N-1-t,t,1};
        for (int k=0; k<Q_H; k++) x[t][k]=sinf(.031f*k+t);
    }
    assert(gpu_experts_submit(g,routes,N,x[0],N));
    const float *out=gpu_experts_finish(g);
    assert(out);
    for (int t=0; t<N; t++) {
        inz_act_quantize(&act,x[N-1-t],Q_H,gu.q.rot_block,gu.q.rot_seed);
        inz_matvec_rows(&gu.q,&act,tmp,0,2*Q_FF);
        for (int i=0; i<Q_FF; i++) tmp[i]=(tmp[i]/(1.0f+expf(-tmp[i])))*tmp[i+Q_FF];
        inz_act_quantize(&act,tmp,Q_FF,dn.q.rot_block,dn.q.rot_seed);
        inz_matvec_rows(&dn.q,&act,cpu,0,Q_H);
        assert(!memcmp(cpu,out+(size_t)t*Q_H,sizeof(cpu)));
    }
    inz_act_free(&act);
    gpu_experts_close(g);
    inz_aligned_free(blob);
    free(e);
}

int main(void) {
    const char *mode = getenv("INZ_CUDA");
    if (mode && !strcmp(mode, "0")) return 77;
    enum { R = 37, K = 320 };
    float w[R*K], x[K], ref[R], out[R];
    uint16_t h[R*K];
    for (int i = 0; i < R*K; i++) {
        w[i] = cosf(i * 0.113f) * 0.17f;
        h[i] = inz_f32_to_f16(w[i]);
    }
    inz_act act;
    inz_act_alloc(&act, K);
    const int types[] = {INZ_T_F32, INZ_T_F16, INZ_T_Q4L, INZ_T_Q8G};
    for (int i = 0; i < 4; i++) {
        int type = types[i];
        void *packed = NULL;
        lin matrix;
        if (i < 2) {
            assert(q_bind_lin(&matrix, type, R, K, i ? (void *)h : (void *)w));
        } else {
            packed = inz_aligned(64, inz_qmat_bytes(type, R, K));
            inz_quant_params params = {.type = type, .rot_block = 64, .rot_seed = 123, .threads = 1};
            inz_quantize(w, R, K, &params, packed);
            assert(q_bind_lin(&matrix, type, R, K, packed));
        }
        gpu_head *gpu = gpu_open(&matrix, i == 0);
        if (!gpu && !i) { inz_act_free(&act); return 77; }
        assert(gpu);
        for (int t = 0; t < 5; t++) {
            for (int k = 0; k < K; k++) x[k] = sinf(k * 0.21f + t);
            if (i == 0) inz_matvec_f32_rows(w, K, x, ref, 0, R);
            else if (i == 1) inz_matvec_f16_rows(h, K, x, ref, 0, R);
            else {
                inz_act_quantize(&act, x, K, matrix.q.rot_block, matrix.q.rot_seed);
                inz_matvec_rows(&matrix.q, &act, ref, 0, R);
            }
            assert(gpu_submit(gpu, &matrix, &act, x, K, 1));
            assert(gpu_finish(gpu, out, R, 1));
            for (int r = 0; r < R; r++)
                assert(ref[r] == out[r]);
        }
        float multi[INZ_GPU_BATCH][K], outputs[INZ_GPU_BATCH][R + 1];
        inz_act acts[INZ_GPU_BATCH];
        for (int n = 0; n < INZ_GPU_BATCH; n++) {
            inz_act_alloc(&acts[n], K);
            for (int k = 0; k < K; k++) multi[n][k] = cosf(k * .35f + n);
            outputs[n][R] = 12345;
        }
        assert(gpu_submit(gpu, &matrix, acts, multi[0], K, INZ_GPU_BATCH));
        assert(gpu_finish(gpu, outputs[0], R + 1, INZ_GPU_BATCH));
        for (int n = 0; n < INZ_GPU_BATCH; n++) {
            if (!i) inz_matvec_f32_rows(w, K, multi[n], ref, 0, R);
            else if (i == 1) inz_matvec_f16_rows(h, K, multi[n], ref, 0, R);
            else inz_matvec_rows(&matrix.q, &acts[n], ref, 0, R);
            for (int r = 0; r < R; r++)
                assert(ref[r] == outputs[n][r]);
            assert(outputs[n][R] == 12345);
            inz_act_free(&acts[n]);
        }
        if (type == INZ_T_F16) {
            int32_t ids[] = {R-1, 0, 7};
            assert(gpu_gather(gpu, multi[0], ids, 3, out));
            for (int r = 0; r < 3; r++) assert(fabsf(out[r] - outputs[0][ids[r]]) < 1e-4f);
        }
        if (type == INZ_T_Q8G) test_prefill(gpu,&matrix);
        gpu_close(gpu);
        inz_aligned_free(packed);
    }
    inz_act_free(&act);
    test_expert_batch();
    return 0;
}
