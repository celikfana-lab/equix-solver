/*
 * cpu_mirror.cpp -- run the CUDA kernel's solver logic on the CPU.
 *
 * This is a test harness, not part of the package.  The kernel template is
 * compiled as ordinary C++ with the CUDA builtins replaced by a 96-thread
 * pthread block.  It lets a machine without a GPU exercise the exact
 * bucket-matching, solution-building, HashX interpretation and Tor BLAKE2b
 * code that the real kernel runs.
 */

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <string>
#include <thread>
#include <vector>

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

struct Dim3 { unsigned x, y, z; };
static thread_local Dim3 threadIdx, blockIdx, gridDim;
static Dim3 blockDim = {96, 1, 1};
static pthread_barrier_t g_barrier;
static pthread_barrier_t g_warp_barrier[8];
static int g_threads = 96;

static inline void cpu_barrier(void) { pthread_barrier_wait(&g_barrier); }
static inline void cpu_syncwarp(void)
{
    pthread_barrier_wait(&g_warp_barrier[threadIdx.x / 32]);
}
static inline u64 cpu_umul64hi(u64 a, u64 b)
{
    return (u64)(((__uint128_t)a * (__uint128_t)b) >> 64);
}
static inline long long cpu_mul64hi(long long a, long long b)
{
    return (long long)(((__int128)a * (__int128)b) >> 64);
}
static inline u32 atomicAdd(u32* p, u32 v)
{
    return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST);
}
static inline u32 atomicCAS(u32* p, u32 cmp, u32 val)
{
    u32 old = __atomic_load_n(p, __ATOMIC_SEQ_CST);
    while (old == cmp) {
        if (__atomic_compare_exchange_n(p, &old, val, false,
                                        __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
            return cmp;
        }
    }
    return old;
}

#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__
#define __global__
#define __constant__ static const
#define __shared__
#define __align__(x)
#define __syncthreads() cpu_barrier()
#define __syncwarp() cpu_syncwarp()
#define __threadfence() std::atomic_thread_fence(std::memory_order_seq_cst)
#define __umul64hi cpu_umul64hi
#define __mul64hi cpu_mul64hi

u8 smem[65536];
#include "../cuda/equix_kernel.cu"

extern "C" {
typedef struct ex_ref_ctx ex_ref_ctx;
ex_ref_ctx* ex_ref_alloc(void);
void ex_ref_free(ex_ref_ctx*);
int ex_ref_solve(ex_ref_ctx*, const void*, size_t, u16 (*)[8], u32*, u32*);
int ex_ref_verify(ex_ref_ctx*, const void*, size_t, const u16[8]);
int ex_ref_export(ex_ref_ctx*, const void*, size_t, u64[4], u64[512], u32*);
int ex_ref_hashx(ex_ref_ctx*, const void*, size_t, u64, u8[8]);
int ex_ref_hashx_table(ex_ref_ctx*, const void*, size_t, u64[65536]);
int ex_ref_blake2b4(const void*, size_t, u8[4]);
}

struct RunResult {
    u32 count;
    u16 sols[MAX_SOLS][8];
    u32 blake_r[2];
};

static void run_mirror(const u8* challenge, size_t len, RunResult* out)
{
    ex_ref_ctx* ref = ex_ref_alloc();
    u64 keys[4];
    u64 prog[512];
    u32 psize = 0;
    if (ex_ref_export(ref, challenge, len, keys, prog, &psize) != 0) {
        std::fprintf(stderr, "export failed\n");
        std::exit(2);
    }
    for (u32 in = 0; in < 8; in++) {
        u8 expect[8];
        ex_ref_hashx(ref, challenge, len, in, expect);
        u64 got = hashx_eval(prog, psize, keys[0], keys[1], keys[2], keys[3], in);
        u64 want = 0;
        std::memcpy(&want, expect, 8);
        if (got != want) {
            std::fprintf(stderr, "HASHX MISMATCH input=%u got=%016llx want=%016llx\n",
                         in, (unsigned long long)got, (unsigned long long)want);
            std::exit(4);
        }
    }
    {
        static u64 table[65536];
        if (ex_ref_hashx_table(ref, challenge, len, table) == 0) {
            u32 mism = 0, first = 0;
            for (u32 in = 0; in < 65536; in++) {
                u64 got = hashx_eval(prog, psize, keys[0], keys[1], keys[2],
                                     keys[3], in);
                if (got != table[in]) {
                    if (mism == 0) first = in;
                    mism++;
                }
            }
            if (mism != 0) {
                std::fprintf(stderr,
                             "HASHX TABLE MISMATCH: %u/65536 first input %u "
                             "got=%016llx want=%016llx\n",
                             mism, first, (unsigned long long)hashx_eval(
                                 prog, psize, keys[0], keys[1], keys[2], keys[3],
                                 first),
                             (unsigned long long)table[first]);
            }
        }
    }
    Heap* heap = (Heap*)std::calloc(1, sizeof(Heap));
    FineScratch* fine = (FineScratch*)std::calloc(MATCH_WARPS, sizeof(FineScratch));
    static u16 shared_sols[MAX_SOLS][8];
    static u32 shared_count;
    static u64 g_prog[512];
    std::memcpy(g_prog, prog, sizeof(g_prog));
    shared_count = 0;
    std::memset(shared_sols, 0, sizeof(shared_sols));

    pthread_barrier_init(&g_barrier, nullptr, g_threads);
    for (int w = 0; w < 8; w++) {
        pthread_barrier_init(&g_warp_barrier[w], nullptr, 32);
    }
    std::vector<std::thread> threads;
    for (int t = 0; t < g_threads; t++) {
        threads.emplace_back([&, t]() {
            threadIdx = {(unsigned)t, 0, 0};
            blockIdx = {0, 0, 0};
            gridDim = {1, 0, 0};
            solve_one(g_prog, psize, keys[0], keys[1], keys[2], keys[3], 0,
                      heap, fine, &shared_count, &shared_sols[0][0]);
        });
    }
    for (auto& th : threads) th.join();
    pthread_barrier_destroy(&g_barrier);
    for (int w = 0; w < 8; w++) {
        pthread_barrier_destroy(&g_warp_barrier[w]);
    }

    out->count = shared_count > MAX_SOLS ? MAX_SOLS : shared_count;
    std::memcpy(out->sols, shared_sols, sizeof(out->sols));
    {
        u64 s1 = 0, s2 = 0, s3 = 0;
        for (u32 i = 0; i < NUM_COARSE; i++) {
            s1 += heap->c1[i] > COARSE_ITEMS ? COARSE_ITEMS : heap->c1[i];
            s2 += heap->c2[i] > COARSE_ITEMS ? COARSE_ITEMS : heap->c2[i];
            s3 += heap->c3[i] > COARSE_ITEMS ? COARSE_ITEMS : heap->c3[i];
        }
        std::fprintf(stderr, "stage totals: s1=%llu s2=%llu s3=%llu\n",
                     (unsigned long long)s1, (unsigned long long)s2,
                     (unsigned long long)s3);
        std::fprintf(stderr, "mirror c2 first:");
        for (u32 z = 0; z < 16; z++) {
            std::fprintf(stderr, " %u", heap->c2[z]);
        }
        std::fprintf(stderr, "\n");
    }

    /* Exercise the Tor BLAKE2b device code on this solution too. */
    if (out->count > 0 && len == 100) {
        out->blake_r[0] = tor_effort_value(challenge, challenge + 80, 1, out->sols[0]);
        out->blake_r[1] = tor_effort_value(challenge, challenge + 80, 0xdeadbeefu,
                                          out->sols[0]);
        const u32 efforts[2] = {1u, 0xdeadbeefu};
        for (int e = 0; e < 2; e++) {
            u8 msg[116];
            u8 digest[4];
            std::memcpy(msg, challenge, 100);
            msg[96] = (u8)(efforts[e] >> 24);
            msg[97] = (u8)(efforts[e] >> 16);
            msg[98] = (u8)(efforts[e] >> 8);
            msg[99] = (u8)efforts[e];
            for (int i = 0; i < 8; i++) {
                msg[100 + 2 * i] = (u8)(out->sols[0][i] & 0xff);
                msg[101 + 2 * i] = (u8)(out->sols[0][i] >> 8);
            }
            if (ex_ref_blake2b4(msg, 116, digest) != 0) {
                std::fprintf(stderr, "host blake2b4 failed\n");
                std::exit(6);
            }
            u32 r = ((u32)digest[0] << 24) | ((u32)digest[1] << 16) |
                    ((u32)digest[2] << 8) | (u32)digest[3];
            if (r != out->blake_r[e]) {
                std::fprintf(stderr, "BLAKE2b MISMATCH effort=%u kernel=%u host=%u\n",
                             efforts[e], out->blake_r[e], r);
                std::exit(7);
            }
        }
    } else {
        out->blake_r[0] = out->blake_r[1] = 0;
    }

    for (u32 i = 0; i < out->count; i++) {
        int v = ex_ref_verify(ref, challenge, len, out->sols[i]);
        if (v != 0) {
            std::fprintf(stderr, "MIRROR INVALID solution %u verify=%d idx=", i, v);
            for (int j = 0; j < 8; j++) {
                std::fprintf(stderr, "%s%04x", j ? " " : "", out->sols[i][j]);
            }
            std::fprintf(stderr, "\n");
            std::exit(3);
        }
    }

    u32 cpu_count = 0, flags = 0;
    u16 cpu_sols[MAX_SOLS][8];
    int rc = ex_ref_solve(ref, challenge, len, cpu_sols, &cpu_count, &flags);
    std::printf("challenge_hex=%s\n", "");
    std::printf("count=%u cpu_count=%u cpu_rc=%d\n", out->count, cpu_count, rc);
    for (u32 i = 0; i < out->count; i++) {
        std::printf("solo=");
        for (int j = 0; j < 8; j++) std::printf("%04x%s", out->sols[i][j], j == 7 ? "" : " ");
        std::printf("\n");
    }
    std::printf("r1=%u r2=%u\n", out->blake_r[0], out->blake_r[1]);
    std::free(heap);
    std::free(fine);
    ex_ref_free(ref);
}

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s CHALLENGE\n", argv[0]);
        return 2;
    }
    std::string s = argv[1];
    RunResult r;
    std::memset(&r, 0, sizeof(r));
    /* A tiny hex decoder keeps this test independent of the Python package. */
    std::vector<u8> data;
    for (size_t i = 0; i + 1 < s.size(); i += 2) {
        unsigned v = 0;
        std::sscanf(s.c_str() + i, "%2x", &v);
        data.push_back((u8)v);
    }
    run_mirror(data.data(), data.size(), &r);
    return 0;
}
