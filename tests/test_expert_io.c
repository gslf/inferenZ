#include <assert.h>
#include "../src/file_io.h"
#include <stdio.h>
#include <string.h>
#include "../src/expert_cache.h"

// Emulate a device cache with the two most popular experts already in VRAM.
static bool in_vram(void *ctx, int key) { (void)ctx; return key < 2; }

int main(int argc, char **argv) {
    assert(argc == 2);
    int fd = open(argv[1], O_WRONLY | O_CREAT | O_EXCL | INZ_BINARY, 0600);
    assert(fd >= 0);
    FILE *f = fdopen(fd, "wb");
    assert(f);
    unsigned char page[4096];
    uint64_t offsets[8];
    for (int k = 0; k < 8; k++) {
        offsets[k] = k * 8192;
        for (int part = 0; part < 2; part++) {
            memset(page, k * 2 + part + 1, sizeof(page));
            assert(fwrite(page, 1, sizeof(page), f) == sizeof(page));
        }
    }
    assert(fclose(f) == 0);
    ec_config cfg = {.path = argv[1], .n_layer = 2, .n_expert = 4, .offset = offsets,
                     .blob_bytes = 8192, .coarse_bytes = 4096, .cache_bytes = 4*8192,
                     .queue_depth = 2, .sqpoll_cpu = -1};
    char err[256];
    ec_cache *cache = ec_open(&cfg, err, sizeof(err));
    if (!cache) { fprintf(stderr, "%s\n", err); remove(argv[1]); return 1; }
    assert(ec_probe_bandwidth(cache, 4) > 0);
    for (int l = 0; l < 2; l++) {
        for (int k = 0; k < 4; k++) ec_prefetch(cache, l, k, 1, EC_COARSE);
        for (int k = 3; k >= 0; k--) {
            int level;
            const uint8_t *p = ec_acquire(cache, l, k, 1, EC_FULL, &level);
            assert(level == EC_FULL);
            for (int i = 0; i < 8192; i++) assert(p[i] == (4*l+k)*2 + (i/4096) + 1);
            ec_release(cache, l, k);
        }
    }
    assert(ec_get_stats(cache)->upgrades > 0);
    ec_close(cache);
    // With scores 8..1, RAM should contain keys 2..5 after splitting the warm set.
    cache = ec_open(&cfg, err, sizeof(err));
    assert(cache);
    for (int k = 0; k < 8; k++)
        for (int i = k; i < 8; i++) ec_device_hit(cache, k);
    char scores[1024];
    int len = snprintf(scores, sizeof(scores), "%s.scores", argv[1]);
    assert(len > 0 && (size_t)len < sizeof(scores));
    assert(ec_save_scores(cache, scores));
    ec_close(cache);
    cfg.device_cached = in_vram;
    cache = ec_open(&cfg, err, sizeof(err));
    assert(cache && ec_load_and_preload(cache, scores) == 6);
    for (int k = 0; k < 8; k++)
        assert(ec_is_resident(cache, k / 4, k % 4) == (k >= 2 && k <= 5));
    int level;
    const uint8_t *p = ec_acquire(cache, 0, 0, 1, EC_FULL, &level);
    assert(level == EC_FULL && p[0] == 1 && p[8191] == 2);
    ec_release(cache, 0, 0);
    ec_close(cache);
    assert(remove(scores) == 0);
    assert(remove(argv[1]) == 0);
}
