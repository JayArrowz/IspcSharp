// Single-threaded diagnostic shim. The original NativeAOT library remains in
// place. Load this shim only from an isolated working directory.
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int (*native_lanes)(void);
static int (*plan)(int *, int *, uint64_t *, uint8_t *, uint64_t *, uint64_t *, int64_t *, int);
static int (*lists)(uint8_t *, uint64_t *, int16_t *, int16_t *, int);
static int (*zones)(int *, int *, int *, int);
static int (*batch)(int, int *, int, int);
static int (*bits)(uint32_t *, uint8_t *, uint8_t *, int, int, int);
static const char *order;
static int warm, mode, player_simd, npc_simd, phase = -1;
static unsigned long paired;
static uint64_t wall, cpu, process;
static FILE *profile;
enum { PLAN, REBUILD, PLAY_BITS, SEARCH, OVERFLOW, NPC_BITS, GPU_PLAYERS, GPU_NPCS, STAGES };
static unsigned long elapsed[STAGES], calls[STAGES], items[STAGES];

static uint64_t now(clockid_t clock) {
    struct timespec ts;
    clock_gettime(clock, &ts);
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

int lanes(void) {
    void *lib = dlopen(getenv("KERNELS"), RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "%s\n", dlerror());
        abort();
    }
    native_lanes = dlsym(lib, "lanes");
    plan = dlsym(lib, "plan_players");
    lists = dlsym(lib, "rebuild");
    zones = dlsym(lib, "npcs");
    batch = dlsym(lib, "gpu_batch");
    bits = dlsym(lib, "pack");
    order = getenv("ORDER");
    warm = atoi(getenv("WARM"));
    profile = fopen(getenv("PROFILE"), "w");
    if (!native_lanes || !plan || !lists || !zones || !bits || !profile || !order || !*order)
        abort();
    fprintf(profile, "tick,mode,start,wall,cpu,process,paired");
    const char *names[] = {"plan", "rebuild", "player_pack", "search", "overflow", "npc_pack",
                           "gpu_players", "gpu_npcs"};
    for (int i = 0; i < STAGES; i++)
        fprintf(profile, ",%s,%s_calls,%s_items", names[i], names[i], names[i]);
    fprintf(profile, "\n");
    return native_lanes();
}

static void tick(int index) {
    uint64_t end = now(CLOCK_MONOTONIC), used = now(CLOCK_THREAD_CPUTIME_ID);
    if (phase >= 0) {
        fprintf(profile, "%d,%d,%lu,%lu,%lu,%lu,%lu", phase, mode, wall, end - wall, used - cpu,
                now(CLOCK_PROCESS_CPUTIME_ID) - process, paired);
        for (int i = 0; i < STAGES; i++)
            fprintf(profile, ",%lu,%lu,%lu", elapsed[i], calls[i], items[i]);
        fprintf(profile, "\n");
        fflush(profile);
    }
    memset(elapsed, 0, sizeof elapsed);
    memset(calls, 0, sizeof calls);
    memset(items, 0, sizeof items);
    phase = index;
    paired = 0;
    // Mode 4 varies only player packing.
    int block = index < 0 ? (index + warm + 24) / 8 : index / 8;
    mode = order[block % strlen(order)] - '0';
    player_simd = mode >= 2;
    npc_simd = mode >= 4 || (mode & 1);
    wall = now(CLOCK_MONOTONIC);
    cpu = now(CLOCK_THREAD_CPUTIME_ID);
    process = now(CLOCK_PROCESS_CPUTIME_ID);
}
static inline void add(int stage, uint64_t start, int count) {
    elapsed[stage] += now(CLOCK_MONOTONIC) - start;
    calls[stage]++;
    items[stage] += count;
}

int gpu_batch(int kind, int *data, int length, int words) {
    static int updates;
    if (!batch) abort();
    if (kind < 0) return batch(kind, data, length, words);
    // Player dispatch precedes the first plan call in GPU runs.
    if (kind == 0) tick(++updates - 22 - warm);
    uint64_t start = now(CLOCK_MONOTONIC);
    int result = batch(kind, data, length, words);
    add(kind == 0 ? GPU_PLAYERS : GPU_NPCS, start, words);
    return result;
}

int plan_players(int *data, int *view, uint64_t *members, uint8_t *flags, uint64_t *priority,
                 uint64_t *state, int64_t *changes, int simd) {
    // 5 stationary + 16 capture/setup ticks precede the warm-up.
    int index = (int)changes[0] - 22 - warm;
    if (index != phase)
        tick(index);
    uint64_t start = now(CLOCK_MONOTONIC);
    int n = plan(data, view, members, flags, priority, state, changes, mode == 5 ? simd : player_simd);
    add(PLAN, start, n);
    return n;
}

int rebuild(uint8_t *flags, uint64_t *members, int16_t *low, int16_t *high, int simd) {
    uint64_t start = now(CLOCK_MONOTONIC);
    int n = lists(flags, members, low, high, player_simd);
    add(REBUILD, start, n);
    return n;
}

int npcs(int *data, int *view, int *seen, int simd) {
    uint64_t start = now(CLOCK_MONOTONIC);
    int n = zones(data, view, seen, mode == 5 ? simd : npc_simd);
    add(view[8] ? OVERFLOW : SEARCH, start, n);
    return n;
}

int pack(uint32_t *fields, uint8_t *lengths, uint8_t *dest, int count, int split, int kind) {
    int npc = kind & 2;
    uint64_t start = now(CLOCK_MONOTONIC);
    int path = npc ? 2 | npc_simd : (mode == 4 ? 0 : player_simd);
    int n = bits(fields, lengths, dest, count, split, path);
    add(npc ? NPC_BITS : PLAY_BITS, start, count);
    paired += split > 0 && split < count;
    return n;
}
