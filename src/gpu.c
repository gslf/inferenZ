#include "gpu.h"
#include "cuda_head.h"
#include "util.h"
#ifdef _WIN32
#include <windows.h>
typedef HMODULE module;
#define symbol GetProcAddress
#define unload FreeLibrary
static module load_module(void) {
    wchar_t path[32768];
    DWORD n = GetModuleFileNameW(NULL, path, 32768);
    if (!n || n >= 32768) return NULL;
    wchar_t *base = wcsrchr(path, L'\\');
    if (!base || (base - path) + 14 >= 32768) return NULL;
    wcscpy(base + 1, L"inz_cuda.dll");
    return LoadLibraryExW(path, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
}
#else
#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>
typedef void *module;
#define symbol dlsym
#define unload dlclose
static module load_module(void) {
    char path[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (n <= 0 || (size_t)n >= sizeof(path) - 1) return NULL;
    path[n] = 0;
    char *base = strrchr(path, '/');
    if (!base || (size_t)(base - path) + sizeof("/libinz_cuda.so") > sizeof(path)) return NULL;
    strcpy(base + 1, "libinz_cuda.so");
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
}
#endif

struct gpu_head {
    module lib;
    void *ctx;
    inz_gpu_submit *submit;
    inz_gpu_finish *finish;
    inz_gpu_gather *gather;
    inz_gpu_destroy *destroy;
};

gpu_head *gpu_open(const lin *w, bool verbose) {
#ifdef INZ_CPU_ONLY
    return NULL;
#endif
    if (w->type != INZ_T_F16 && w->type != INZ_T_F32 && w->type != INZ_T_Q4L && w->type != INZ_T_Q8G) return NULL;
    module lib = load_module();
    if (!lib) { LOGV("CUDA module unavailable"); return NULL; }
    inz_gpu_create *create = (inz_gpu_create *)symbol(lib, "inz_cuda_create");
    inz_gpu_submit *submit = (inz_gpu_submit *)symbol(lib, "inz_cuda_submit");
    inz_gpu_finish *finish = (inz_gpu_finish *)symbol(lib, "inz_cuda_finish");
    inz_gpu_gather *gather = (inz_gpu_gather *)symbol(lib, "inz_cuda_gather");
    inz_gpu_destroy *destroy = (inz_gpu_destroy *)symbol(lib, "inz_cuda_destroy");
    if (!create || !submit || !finish || !gather || !destroy) { unload(lib); return NULL; }
    const void *weights = w->type == INZ_T_F16 ? (const void *)w->h :
                          w->type == INZ_T_F32 ? (const void *)w->f : (const void *)w->q.q;
    char msg[256] = "out of memory";
    void *ctx = create(w->type, w->rows, w->cols, weights, w->q.d, w->q.lut, strstr(inz_kernel_isa(), "VNNI") != NULL, msg, sizeof(msg));
    if (!ctx) { LOGI("CUDA projection unavailable (%s), using CPU", msg); unload(lib); return NULL; }
    gpu_head *g = inz_malloc(sizeof(*g));
    *g = (gpu_head){lib, ctx, submit, finish, gather, destroy};
    if (verbose) LOGI("CUDA device: %s", msg);
    return g;
}

bool gpu_submit(gpu_head *g, const lin *w, inz_act *acts, const float *x, int stride, int n) {
    if (n < 1 || n > INZ_GPU_BATCH) return false;
    inz_gpu_input inputs[INZ_GPU_BATCH];
    for (int i = 0; i < n; i++) {
        const float *row = x + (size_t)i * stride;
        if (w->type == INZ_T_F16 || w->type == INZ_T_F32) inputs[i] = (inz_gpu_input){row, NULL, NULL};
        else {
            inz_act *a = &acts[i];
            inz_act_quantize(a, row, w->cols, w->q.rot_block, w->q.rot_seed);
            inputs[i] = (inz_gpu_input){a->q, a->s, a->bsum};
        }
    }
    return g->submit(g->ctx, inputs, n);
}

bool gpu_finish(gpu_head *g, float *out, int stride, int n) { return g->finish(g->ctx, out, stride, n); }

bool gpu_gather(gpu_head *g, const float *x, const int32_t *ids, int count, float *out) {
    return g->gather(g->ctx, x, ids, count, out);
}

void gpu_close(gpu_head *g) {
    if (!g) return;
    g->destroy(g->ctx);
    unload(g->lib);
    free(g);
}

struct gpu_expert_cache {
    module lib;
    void *ctx;
    inz_mix_load *mix_load;
    inz_mix_submit *mix_submit;
    inz_moe_shared *shared;
    inz_moe_upload *upload;
    inz_moe_submit *submit;
    inz_moe_finish *finish;
    inz_gpu_destroy *destroy;
    int capacity, used;
    int *slots, *keys;
    uint32_t *visits, rng;
    size_t down;
    bool failed;
};

gpu_expert_cache *gpu_experts_open(inz_engine *e, int keys) {
#ifdef INZ_CPU_ONLY
    return NULL;
#endif
    const char *mode = getenv("INZ_CUDA");
    if ((mode && !strcmp(mode,"0")) || e->imx_path || e->expert_type != INZ_T_Q4L) return NULL;
    module lib = load_module();
    if (!lib) return NULL;
    gpu_expert_cache *g = inz_calloc(1, sizeof(*g));
    g->lib = lib;
    inz_moe_workspace *workspace = (inz_moe_workspace *)symbol(lib,"inz_cuda_moe_workspace");
    inz_moe_reserve *reserve = (inz_moe_reserve *)symbol(lib,"inz_cuda_moe_reserve");
    g->destroy = (inz_gpu_destroy *)symbol(lib,"inz_cuda_moe_destroy");
    g->mix_load = (inz_mix_load *)symbol(lib,"inz_cuda_mix_load");
    g->mix_submit = (inz_mix_submit *)symbol(lib,"inz_cuda_mix_submit");
    g->shared = (inz_moe_shared *)symbol(lib,"inz_cuda_moe_shared");
    g->upload = (inz_moe_upload *)symbol(lib,"inz_cuda_moe_upload");
    g->submit = (inz_moe_submit *)symbol(lib,"inz_cuda_moe_submit");
    g->finish = (inz_moe_finish *)symbol(lib,"inz_cuda_moe_finish");
    if (workspace && reserve && g->shared && g->destroy && g->upload && g->submit && g->finish)
        g->ctx = workspace(e->blob_bytes, e->gu_bytes, strstr(inz_kernel_isa(),"VNNI") != NULL);
    if (!g->ctx) { gpu_experts_close(g); return NULL; }
    int nl = e->n_layer + (int)e->mtp.present;
    for (int l = 0; l < nl; l++) {
        q_layer *L = l == e->n_layer ? &e->mtp.L : &e->L[l];
        gpu_mixer_load(g,&L->ahc,2*l);
        gpu_mixer_load(g,&L->mhc,2*l+1);
        L->gpu_shared = gpu_expert_shared(g,l,&L->sh_gu,&L->sh_down);
    }
    g->capacity = reserve(g->ctx, keys);
    if (!g->capacity) { gpu_experts_close(g); return NULL; }
    g->down = e->gu_bytes;
    g->slots = inz_calloc(keys, sizeof(int));
    g->keys = inz_malloc(sizeof(int)*g->capacity);
    g->visits = inz_calloc(keys, sizeof(*g->visits));
    LOGI("CUDA routed experts: %d slots, %.2f GiB VRAM", g->capacity, g->capacity * e->blob_bytes / 1073741824.0);
    return g;
}

void gpu_experts_close(gpu_expert_cache *g) {
    if (!g) return;
    if (g->ctx) g->destroy(g->ctx);
    unload(g->lib);
    free(g->slots); free(g->keys); free(g->visits); free(g);
}

static bool device_rotation(int rot, int cols) {
    return rot == 0 || (rot > 0 && rot <= 256 && !(rot & (rot-1)) && cols % rot == 0);
}

void gpu_mixer_load(gpu_expert_cache *g, hcw *w, int id) {
    if (g && g->mix_load && g->mix_submit && w->down.type==INZ_T_Q8G && w->up.type==INZ_T_Q8G &&
        device_rotation(w->down.q.rot_block,w->down.cols) && device_rotation(w->up.q.rot_block,w->up.cols) &&
        g->mix_load(g->ctx,id,w->down.q.q-sizeof(inz_qhdr),w->up.q.q-sizeof(inz_qhdr))) w->gpu_id=id+1;
}
bool gpu_mixer_submit(gpu_expert_cache *g,int id,const float *x,int n) {
    return !g->failed && g->mix_submit(g->ctx,id-1,x,n);
}

bool gpu_expert_shared(gpu_expert_cache *g, int l, const lin *gu, const lin *dn) {
    if (!g || gu->type != INZ_T_Q8G || dn->type != INZ_T_Q8G || !device_rotation(gu->q.rot_block,gu->cols) || !device_rotation(dn->q.rot_block,dn->cols))
        return false;
    return g->shared(g->ctx,l,gu->q.q-sizeof(inz_qhdr),dn->q.q-sizeof(inz_qhdr));
}

// Give each layer a share of the untrained device cache during the first prompt.
int gpu_expert_prefill_budget(const gpu_expert_cache *g) {
    if (!g || g->failed) return 0;
    // Leave most slots free for the actual continuation. Populating the whole
    // cache from a single prompt delays the first token and admits rare routes.
    int limit = (g->capacity / (Q_N_LAYER + 1) + 2) / 3;
    int free_slots = g->capacity - g->used;
    return free_slots < limit ? free_slots : limit;
}

int gpu_expert_resident(const gpu_expert_cache *g) { return g && !g->failed ? g->used : 0; }

bool gpu_expert_cached(const gpu_expert_cache *g, int key) {
    return g && !g->failed && g->slots[key] != 0;
}

int gpu_expert_slot(gpu_expert_cache *g, int key) {
    if (!g || g->failed) return -1;
    if (g->visits[key] < UINT32_MAX) g->visits[key]++;
    return g->slots[key] - 1;
}

void gpu_expert_admit(gpu_expert_cache *g, int key, const void *blob, bool warm) {
    if (!g || g->failed || g->slots[key] || (!warm && g->visits[key] < 2)) return;
    int slot = g->used;
    if (slot == g->capacity) {
        if (warm) return;
        // Sample victims. Repeated routes can displace cold startup entries.
        for (int i = 0; i < 8; i++) {
            g->rng = 1664525u * g->rng + 1013904223u;
            int j = g->rng % g->capacity;
            if (slot == g->capacity || g->visits[g->keys[j]] < g->visits[g->keys[slot]]) slot = j;
        }
        if (g->visits[g->keys[slot]] + (uint64_t)2 >= g->visits[key]) return;
    }
    const inz_qhdr *gu = blob, *dn = (const inz_qhdr *)((const char *)blob + g->down);
    if (gu->type != INZ_T_Q4L || dn->type != INZ_T_Q4L || gu->rows != 2*Q_FF || gu->cols != Q_H ||
        dn->rows != Q_H || dn->cols != Q_FF) return;
    const int rg = gu->rot_block, rd = dn->rot_block;
    if (!device_rotation(rg, Q_H) || !device_rotation(rd, Q_FF)) return;
    if (!g->upload(g->ctx, slot, blob)) {
        LOGI("CUDA expert upload failed, continuing on CPU");
        g->failed = true; return;
    }
    if (slot < g->used) g->slots[g->keys[slot]] = 0;
    else g->used++;
    g->slots[key] = slot + 1;
    g->keys[slot] = key;
}

int gpu_experts_submit(gpu_expert_cache *g, const inz_gpu_route *jobs, int count, const float *x, int n) {
    return g->submit(g->ctx, jobs, count, x, n);
}
const float *gpu_experts_finish(gpu_expert_cache *g) { return g->finish(g->ctx); }

struct gpu_prefill {
    void *ctx;
    inz_gemm_compute *run;
    inz_gpu_destroy *destroy;
};

gpu_prefill *gpu_prefill_open(gpu_head *g, int tokens, int rows, int cols) {
    inz_gemm_create *create = (inz_gemm_create *)symbol(g->lib,"inz_cuda_gemm_create");
    inz_gemm_compute *run = (inz_gemm_compute *)symbol(g->lib,"inz_cuda_gemm_compute");
    inz_gpu_destroy *destroy = (inz_gpu_destroy *)symbol(g->lib,"inz_cuda_gemm_destroy");
    if (!create || !run || !destroy) return NULL;
    void *ctx = create(tokens, rows, cols);
    if (!ctx) return NULL;
    gpu_prefill *p = inz_malloc(sizeof(*p));
    *p = (gpu_prefill){ctx,run,destroy};
    return p;
}
bool gpu_prefill_run(gpu_prefill *p, gpu_head *g, const inz_xq *x, float *out) {
    return p->run(p->ctx,g->ctx,x->q,x->s,x->n,out);
}
void gpu_prefill_close(gpu_prefill *p) {
    if (p) { p->destroy(p->ctx); free(p); }
}
