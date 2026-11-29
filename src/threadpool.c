#define _GNU_SOURCE
#include "threadpool.h"

#include <cpuid.h>
#include <immintrin.h>
#ifdef _WIN32
#include <windows.h>
#include <malloc.h>
#else
#include <linux/futex.h>
#include <sys/syscall.h>
#endif
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define TP_MAX 256

struct tp_pool {
    int n;
    int cpus[TP_MAX];
    pthread_t th[TP_MAX];
    _Alignas(64) atomic_uint gen;      // job generation, workers wait for change
    _Alignas(64) atomic_llong cursor;  // next item to hand out
    _Alignas(64) atomic_int pending;   // workers still running current job
#ifdef _WIN32
    // High word identifies the dispatch. The low word counts workers that
    // acquired its callback, with bit 31 set once the caller closes admission.
    _Alignas(64) atomic_uint_fast64_t epoch;
#endif
    _Alignas(64) atomic_int quit;
    int64_t n_items, grain;
    tp_fn fn;
    void *ctx;
    bool each;
    tp_stats stats;
    bool collect;
};

static double tnow(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int g_waitpkg = -1;
bool tp_has_waitpkg(void) {
    if (g_waitpkg < 0) {
        unsigned a, b, c, d;
        g_waitpkg = __get_cpuid_count(7, 0, &a, &b, &c, &d) ? (int)((c >> 5) & 1) : 0;
    }
    return g_waitpkg;
}

#ifdef _WIN32
static void wait_gen(atomic_uint *addr, unsigned seen) {
    WaitOnAddress(addr, &seen, sizeof(seen), INFINITE);
}
static void wake_workers(atomic_uint *addr) { WakeByAddressAll(addr); }

void tp_detect_topology(tp_topology *t) {
    memset(t, 0, sizeof(*t));
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &bytes);
    char *buf = malloc(bytes);
    unsigned fastest = 0;
    if (buf && GetLogicalProcessorInformationEx(RelationProcessorCore, (void *)buf, &bytes)) {
        for (DWORD off = 0; off < bytes;) {
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *info = (void *)(buf + off);
            PROCESSOR_RELATIONSHIP *core = &info->Processor;
            if (core->EfficiencyClass > fastest) fastest = core->EfficiencyClass;
            int first = 1;
            for (int j = 0; j < core->GroupCount; j++) {
                GROUP_AFFINITY mask = core->GroupMask[j];
                for (int bit = 0; bit < 64 && t->n_cpu < TP_MAX; bit++) {
                    if (!(mask.Mask & ((KAFFINITY)1 << bit))) continue;
                    int i = t->n_cpu++;
                    t->cpu_id[i] = 64 * mask.Group + bit;
                    t->cpu_class[i] = core->EfficiencyClass;
                    t->first_sibling[i] = first;
                    first = 0;
                }
            }
            off += info->Size;
        }
    }
    free(buf);
    if (!t->n_cpu) {
        t->n_cpu = 1;
        t->first_sibling[0] = 1;
    }
    for (int i = 0; i < t->n_cpu; i++) {
        t->cpu_class[i] = (unsigned)t->cpu_class[i] < fastest;
        if (t->cpu_class[i]) t->n_e++;
        else { t->n_p++; t->n_p_cores += t->first_sibling[i]; }
    }
}
#else
static void wait_gen(atomic_uint *addr, unsigned seen) {
    syscall(SYS_futex, (unsigned *)addr, FUTEX_WAIT_PRIVATE, seen, NULL, NULL, 0);
}
static void wake_workers(atomic_uint *addr) {
    syscall(SYS_futex, (unsigned *)addr, FUTEX_WAKE_PRIVATE, 1 << 30, NULL, NULL, 0);
}

static int read_int_file(const char *path, int def) {
    FILE *f = fopen(path, "r");
    if (!f) return def;
    int v = def;
    if (fscanf(f, "%d", &v) != 1) v = def;
    fclose(f);
    return v;
}

void tp_detect_topology(tp_topology *t) {
    memset(t, 0, sizeof(*t));
    int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu > TP_MAX) ncpu = TP_MAX;
    int maxf = 0, minf = 1 << 30;
    for (int i = 0; i < ncpu; i++) {
        char p[128];
        snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        t->cpu_id[i] = i;
        t->max_khz[i] = read_int_file(p, 0);
        if (t->max_khz[i] > maxf) maxf = t->max_khz[i];
        if (t->max_khz[i] && t->max_khz[i] < minf) minf = t->max_khz[i];
    }
    t->n_cpu = ncpu;
    for (int i = 0; i < ncpu; i++) {
        char p[160];
        snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", i);
        int first = read_int_file(p, i);  // "0-1" or "0,1" -> fscanf reads the first number
        t->first_sibling[i] = first == i;
    }
    // Classify by max frequency tiers: top tier = P, lowest tier (if clearly lower) = LP-E.
    for (int i = 0; i < ncpu; i++) {
        int f = t->max_khz[i];
        if (f == 0 || f >= maxf * 0.95) t->cpu_class[i] = 0;
        else if (f <= minf * 1.05 && minf < maxf * 0.6) t->cpu_class[i] = 2;
        else t->cpu_class[i] = 1;
        if (t->cpu_class[i] == 0) { t->n_p++; if (t->first_sibling[i]) t->n_p_cores++; }
        else if (t->cpu_class[i] == 1) t->n_e++;
        else t->n_lp++;
    }
}

#endif

int tp_default_cpus(const tp_topology *t, int *cpus, int max) {
    int k = 0;
    for (int cls = 0; cls < 2; cls++)
        for (int i = 0; i < t->n_cpu && k < max; i++)
            if (t->cpu_class[i] == cls && t->first_sibling[i]) cpus[k++] = t->cpu_id[i];
    if (k == 0)
        for (int i = 0; i < t->n_cpu && k < max; i++) cpus[k++] = t->cpu_id[i];
    return k;
}

static void pin_self(int cpu) {
    if (cpu < 0) return;
#ifdef _WIN32
    GROUP_AFFINITY affinity = {.Mask = (KAFFINITY)1 << (cpu % 64), .Group = (WORD)(cpu / 64)};
    SetThreadGroupAffinity(GetCurrentThread(), &affinity, NULL);
#else
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
#endif
}

static void run_job(tp_pool *p, int tid) {
    double t0 = p->collect ? tnow() : 0;
    uint64_t chunks = 0;
    if (p->each) {
        p->fn(p->ctx, tid, tid + 1, tid);
        chunks = 1;
    } else {
        const int64_t n = p->n_items, g = p->grain;
        for (;;) {
            int64_t b = atomic_fetch_add_explicit(&p->cursor, g, memory_order_relaxed);
            if (b >= n) break;
            int64_t e = b + g < n ? b + g : n;
            p->fn(p->ctx, b, e, tid);
            chunks++;
        }
    }
    if (p->collect) {
        p->stats.busy_s[tid] += tnow() - t0;
        p->stats.chunks[tid] += chunks;
    }
}

typedef struct { tp_pool *p; int tid; } warg;

#if defined(__WAITPKG__)
#define monitor_gen _umonitor
#define idle_wait() _umwait(1, __rdtsc() + 20000)
#else
__attribute__((target("waitpkg"))) static void monitor_gen(void *addr) { _umonitor(addr); }
__attribute__((target("waitpkg"))) static void idle_wait(void) { _umwait(1, __rdtsc() + 20000); }

#endif

#ifdef _WIN32
#define TP_CLOSED UINT64_C(0x80000000)
static bool enter_job(tp_pool *p, unsigned generation) {
    uint_fast64_t epoch = atomic_load_explicit(&p->epoch, memory_order_relaxed);
    while ((epoch >> 32) == generation && !(epoch & TP_CLOSED)) {
        if (atomic_compare_exchange_weak_explicit(&p->epoch, &epoch, epoch + 1,
                memory_order_acquire, memory_order_relaxed)) return true;
    }
    return false;
}
#endif

static void *worker(void *arg) {
    warg *w = arg;
    tp_pool *p = w->p;
    int tid = w->tid;
    free(w);
    pin_self(p->cpus[tid]);
    unsigned seen = 0;  // generation at creation: jobs dispatched before this thread runs are still seen
    const bool wp = tp_has_waitpkg();
    for (;;) {
        // spin phase: ~200us worth of polling, low power with UMWAIT
        unsigned g;
        int spins = 0;
        for (;;) {
            g = atomic_load_explicit(&p->gen, memory_order_acquire);
            if (g != seen || atomic_load_explicit(&p->quit, memory_order_relaxed)) break;
            if (wp) {
                monitor_gen((void *)&p->gen);
                g = atomic_load_explicit(&p->gen, memory_order_acquire);
                if (g != seen) break;
                // ~20k TSC cycles max per wait (C0.1 state, fast wake)
                idle_wait();
                if (++spins > 40) break;
            } else {
                _mm_pause();
                if (++spins > 20000) break;
            }
        }
        if (atomic_load(&p->quit)) return NULL;
        if (g == seen) {
            wait_gen(&p->gen, seen);
            continue;
        }
        seen = g;
#ifdef _WIN32
        if (!enter_job(p, g)) continue;
        run_job(p, tid);
        if (p->each) atomic_fetch_sub_explicit(&p->pending, 1, memory_order_release);
        atomic_fetch_sub_explicit(&p->epoch, 1, memory_order_acq_rel);
#else
        run_job(p, tid);
        atomic_fetch_sub_explicit(&p->pending, 1, memory_order_acq_rel);
#endif
    }
}

tp_pool *tp_create(int n_threads, const int *cpus) {
#ifdef _WIN32
    tp_pool *p = _aligned_malloc(sizeof(*p), 64);
#else
    tp_pool *p = aligned_alloc(64, sizeof(*p));
#endif
    if (!p) return NULL;
    memset(p, 0, sizeof(*p));
    tp_topology topo;
    tp_detect_topology(&topo);
    if (n_threads <= 0) n_threads = topo.n_cpu;
    if (n_threads > TP_MAX) n_threads = TP_MAX;
    p->n = n_threads;
    if (cpus) {
        memcpy(p->cpus, cpus, sizeof(int) * n_threads);
    } else {
        int k = tp_default_cpus(&topo, p->cpus, n_threads);
        for (int cls = 0; cls < 3 && k < n_threads; cls++)
            for (int i = 0; i < topo.n_cpu && k < n_threads; i++) {
                bool used = false;
                for (int j = 0; j < k; j++) used |= p->cpus[j] == topo.cpu_id[i];
                if (topo.cpu_class[i] == cls && !used) p->cpus[k++] = topo.cpu_id[i];
            }
        for (; k < n_threads; k++) p->cpus[k] = -1;
    }
    p->collect = true;
    tp_has_waitpkg();  // initialize before creating workers
    pin_self(p->cpus[0]);
    for (int i = 1; i < n_threads; i++) {
        warg *w = malloc(sizeof(*w));
        w->p = p;
        w->tid = i;
        if (pthread_create(&p->th[i], NULL, worker, w) != 0) {
            free(w);
            p->n = i;
            break;
        }
    }
    return p;
}

void tp_destroy(tp_pool *p) {
    if (!p) return;
    atomic_store(&p->quit, 1);
    atomic_fetch_add(&p->gen, 1);
    wake_workers(&p->gen);
    for (int i = 1; i < p->n; i++) pthread_join(p->th[i], NULL);
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

int tp_size(const tp_pool *p) { return p->n; }
const int *tp_cpus(const tp_pool *p) { return p->cpus; }

static void dispatch(tp_pool *p) {
    p->stats.jobs++;
    if (p->n == 1) { run_job(p, 0); return; }
    atomic_store_explicit(&p->pending, p->n - 1, memory_order_relaxed);
#ifdef _WIN32
    unsigned next = atomic_load_explicit(&p->gen, memory_order_relaxed) + 1;
    atomic_store_explicit(&p->epoch, (uint64_t)next << 32, memory_order_release);
#endif
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
    wake_workers(&p->gen);
    run_job(p, 0);
#ifdef _WIN32
    // A worker descheduled before claiming any work cannot delay the next
    // projection. tp_each still runs exactly once on every worker.
    if (p->each)
        while (atomic_load_explicit(&p->pending, memory_order_acquire)) _mm_pause();
    uint_fast64_t active = atomic_fetch_or_explicit(&p->epoch, TP_CLOSED, memory_order_acq_rel);
    while ((uint32_t)active & (TP_CLOSED - 1)) {
        _mm_pause();
        active = atomic_load_explicit(&p->epoch, memory_order_acquire);
    }
#else
    while (atomic_load_explicit(&p->pending, memory_order_acquire) != 0) _mm_pause();
#endif
}

void tp_for(tp_pool *p, int64_t n, int64_t grain, tp_fn fn, void *ctx) {
    if (n <= 0) return;
    if (grain < 1) grain = 1;
    p->fn = fn;
    p->ctx = ctx;
    p->n_items = n;
    p->grain = grain;
    p->each = false;
    atomic_store_explicit(&p->cursor, 0, memory_order_relaxed);
    if (n <= grain) {  // too small to be worth waking anyone
        double t0 = p->collect ? tnow() : 0;
        fn(ctx, 0, n, 0);
        if (p->collect) { p->stats.busy_s[0] += tnow() - t0; p->stats.chunks[0]++; }
        return;
    }
    dispatch(p);
}

void tp_each(tp_pool *p, tp_fn fn, void *ctx) {
    p->fn = fn;
    p->ctx = ctx;
    p->each = true;
    dispatch(p);
}

const tp_stats *tp_get_stats(const tp_pool *p) { return &p->stats; }
void tp_reset_stats(tp_pool *p) { memset(&p->stats, 0, sizeof(p->stats)); }
