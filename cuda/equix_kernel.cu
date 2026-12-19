/*
 * equix_kernel.cu -- Tor-compatible Equi-X solver kernels for NVIDIA GPUs.
 *
 * This file is intentionally self-contained (no #includes): it is compiled
 * either offline to PTX/CUBIN or at run time with NVRTC.
 *
 * Two entry points use the same solving core:
 *
 *   equix_solve_kernel : one generic Equi-X solve per job.  A job is a full
 *                        HashX challenge (any length, up to the caller's
 *                        choice); the CPU has already built its HashX program
 *                        and SipHash key.
 *
 *   equix_tor_kernel   : Tor hs_pow_solve()'s loop.  A job is one nonce; the
 *                        kernel checks BLAKE2b(C || N || E || S) and the
 *                        R*E <= UINT32_MAX condition itself, then asks the
 *                        other blocks to stop.
 *
 * One block owns one 2.9 MiB work heap and walks a grid-stride list of jobs.
 * Stage 0 hashes all 65536 inputs with a HashX interpreter; stages 1-3 are
 * bucket-pair join passes, one warp per coarse bucket pair.
 */

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define INDEX_SPACE 65536u
#define NUM_COARSE 256u
#define NUM_FINE 128u
#define COARSE_ITEMS 336u
#define FINE_ITEMS 12u
#define MATCH_WARPS 3u
#define MAX_SOLS 8u

#define SMEM_PROG_BYTES 4096u
#define SMEM_FINE_BYTES 3584u
#define SMEM_FINE_TOTAL (MATCH_WARPS * SMEM_FINE_BYTES)
#define SMEM_SOL_COUNT_OFF (SMEM_PROG_BYTES + SMEM_FINE_TOTAL)
#define SMEM_SOLS_OFF (SMEM_SOL_COUNT_OFF + 16u)
#define SMEM_TOTAL (SMEM_SOLS_OFF + MAX_SOLS * 8u * 2u)

/*
 * Layout mirrors Tor's solver_heap, with u64 stage data at every stage.  It is
 * about 2.93 MB per block; a 64-block launch on a 16 GB T4 uses ~188 MB.
 */
struct Heap {
    u16 s1_idx[NUM_COARSE * COARSE_ITEMS];
    u32 s2_idx[NUM_COARSE * COARSE_ITEMS];
    u32 s3_idx[NUM_COARSE * COARSE_ITEMS];
    u64 s1_data[NUM_COARSE * COARSE_ITEMS];
    u64 s2_data[NUM_COARSE * COARSE_ITEMS];
    u64 s3_data[NUM_COARSE * COARSE_ITEMS];
    u32 c1[NUM_COARSE];
    u32 c2[NUM_COARSE];
    u32 c3[NUM_COARSE];
};

struct FineScratch {
    u32 counts[NUM_FINE];
    u16 items[NUM_FINE * FINE_ITEMS];
};

/* Generic result: up to eight 8-index solutions.  136 bytes. */
struct EquixResult {
    u32 count;
    u32 pad;
    u16 idx[MAX_SOLS][8];
};

/* Tor effort-check result.  44 bytes. */
struct TorHit {
    u32 found;
    u32 job;
    u32 pad;
    u16 idx[8];
    u8 nonce[16];
};

/* ------------------------------------------------------------------ */
/* HashX: SipHash register expansion + interpreter + finalisation.     */
/* ------------------------------------------------------------------ */

__device__ __forceinline__ u64 rotl64(u64 x, u32 b)
{
    return (x << b) | (x >> (64u - b));
}

#define SIPROUND(v0, v1, v2, v3)                 \
    do {                                         \
        (v0) += (v1); (v2) += (v3);              \
        (v1) = rotl64((v1), 13);                 \
        (v3) = rotl64((v3), 16);                 \
        (v1) ^= (v0); (v3) ^= (v2);              \
        (v0) = rotl64((v0), 32);                 \
        (v2) += (v1); (v0) += (v3);              \
        (v1) = rotl64((v1), 17);                 \
        (v3) = rotl64((v3), 21);                 \
        (v1) ^= (v2); (v3) ^= (v0);              \
        (v2) = rotl64((v2), 32);                 \
    } while (0)

/*
 * HashX's initial register file.  This is SipHash-2-4's counter mode with a
 * 512-bit output state, exactly as in Tor's hashx_siphash24_ctr_state512().
 */
__device__ __forceinline__ void hashx_expand(u64 k0, u64 k1, u64 k2, u64 k3,
                                              u32 input, u64 r[8])
{
    u64 v0 = k0, v1 = k1, v2 = k2, v3 = k3;
    u64 in = (u64)input;

    v1 ^= 0xeeULL;
    v3 ^= in;
    SIPROUND(v0, v1, v2, v3);
    SIPROUND(v0, v1, v2, v3);

    v0 ^= in;
    v2 ^= 0xeeULL;
    SIPROUND(v0, v1, v2, v3);
    SIPROUND(v0, v1, v2, v3);
    SIPROUND(v0, v1, v2, v3);
    SIPROUND(v0, v1, v2, v3);

    r[0] = v0; r[1] = v1; r[2] = v2; r[3] = v3;

    v1 ^= 0xddULL;
    SIPROUND(v0, v1, v2, v3);
    SIPROUND(v0, v1, v2, v3);
    SIPROUND(v0, v1, v2, v3);
    SIPROUND(v0, v1, v2, v3);

    r[4] = v0; r[5] = v1; r[6] = v2; r[7] = v3;
}

/* Shared by the interpreter and the program-specialized JIT variant. */
__device__ __forceinline__ u64 hashx_finalize(u64 r[8], u64 k0, u64 k1,
                                               u64 k2, u64 k3)
{
    r[0] += k0;
    r[1] += k1;
    r[6] += k2;
    r[7] += k3;
    {
        u64 a = r[0], b = r[1], c = r[2], d = r[3];
        SIPROUND(a, b, c, d);
        r[0] = a; r[1] = b; r[2] = c; r[3] = d;
    }
    {
        u64 a = r[4], b = r[5], c = r[6], d = r[7];
        SIPROUND(a, b, c, d);
        r[4] = a; r[5] = b; r[6] = c; r[7] = d;
    }
    return r[0] ^ r[4];
}

/*
 * Evaluate H_X(input) and return the 64-bit little-endian hash value Equi-X
 * uses (the first 8 bytes of HashX's output).
 *
 * Packed instruction:
 *   op = bits 0..7, dst = 8..10, src = 11..13, imm32 = 14..45
 */
/* BEGIN HASHX_EVAL */
__device__ __forceinline__ u64 hashx_eval(const u64* prog, u32 code_size,
                                           u64 k0, u64 k1, u64 k2, u64 k3,
                                           u32 input)
{
    u64 r[8];
    u32 pc = 0;
    u32 target = 0;
    u32 result = 0;
    int branch_enable = 1;

    hashx_expand(k0, k1, k2, k3, input, r);

    while (pc < code_size) {
        u64 ins = prog[pc];
        u32 op = (u32)(ins & 0xffULL);
        u32 dst = (u32)((ins >> 8) & 7ULL);
        u32 src = (u32)((ins >> 11) & 7ULL);
        u32 imm = (u32)(ins >> 14);

        switch (op) {
        case 0: { /* UMULH_R */
            u64 v = __umul64hi(r[dst], r[src]);
            r[dst] = v;
            result = (u32)v;
            break;
        }
        case 1: { /* SMULH_R */
            u64 v = (u64)__mul64hi((long long)r[dst], (long long)r[src]);
            r[dst] = v;
            result = (u32)v;
            break;
        }
        case 2: /* MUL_R */
            r[dst] *= r[src];
            break;
        case 3: /* SUB_R */
            r[dst] -= r[src];
            break;
        case 4: /* XOR_R */
            r[dst] ^= r[src];
            break;
        case 5: /* ADD_RS */
            r[dst] += r[src] << (imm & 63u);
            break;
        case 6: /* ROR_C */
            if ((imm & 63u) != 0u) {
                r[dst] = (r[dst] >> (imm & 63u)) | (r[dst] << (64u - (imm & 63u)));
            }
            break;
        case 7: /* ADD_C, sign-extended 32-bit immediate */
            r[dst] += (u64)(long long)(int)imm;
            break;
        case 8: /* XOR_C */
            r[dst] ^= (u64)(long long)(int)imm;
            break;
        case 9: /* TARGET */
            target = pc;
            break;
        case 10: /* BRANCH */
            if (branch_enable && (result & imm) == 0u) {
                pc = target + 1u;
                branch_enable = 0;
                continue;
            }
            break;
        default:
            break;
        }
        pc++;
    }

    return hashx_finalize(r, k0, k1, k2, k3);
}
/* END HASHX_EVAL */

/* ------------------------------------------------------------------ */
/* Equi-X join stages.                                                 */
/* ------------------------------------------------------------------ */

__device__ __forceinline__ u32 tree_cmp2(const u16* p, const u16* q)
{
    u32 a = (u32)p[0] | ((u32)p[1] << 16);
    u32 b = (u32)q[0] | ((u32)q[1] << 16);
    return a <= b;
}

__device__ __forceinline__ u32 tree_cmp4(const u16* p, const u16* q)
{
    u64 a = (u64)p[0] | ((u64)p[1] << 16) | ((u64)p[2] << 32) | ((u64)p[3] << 48);
    u64 b = (u64)q[0] | ((u64)q[1] << 16) | ((u64)q[2] << 32) | ((u64)q[3] << 48);
    return a <= b;
}

__device__ __forceinline__ void swap_u16(u16* a, u16* b)
{
    u16 t = *a;
    *a = *b;
    *b = t;
}

__device__ __forceinline__ void build_solution_stage1(u16* out, const Heap* h, u32 root)
{
    u32 bucket = root & 255u;
    u32 bucket_inv = (0u - bucket) & 255u;
    u32 left_idx = root >> 17;
    u32 right_idx = (root >> 8) & 511u;
    out[0] = h->s1_idx[bucket * COARSE_ITEMS + left_idx];
    out[1] = h->s1_idx[bucket_inv * COARSE_ITEMS + right_idx];
    if (out[0] > out[1]) {
        swap_u16(&out[0], &out[1]);
    }
}

__device__ __forceinline__ void build_solution_stage2(u16* out, const Heap* h, u32 root)
{
    u32 bucket = root & 255u;
    u32 bucket_inv = (0u - bucket) & 255u;
    u32 left_idx = root >> 17;
    u32 right_idx = (root >> 8) & 511u;
    u32 left = h->s2_idx[bucket * COARSE_ITEMS + left_idx];
    u32 right = h->s2_idx[bucket_inv * COARSE_ITEMS + right_idx];
    build_solution_stage1(&out[0], h, left);
    build_solution_stage1(&out[2], h, right);
    if (!tree_cmp2(&out[0], &out[2])) {
        swap_u16(&out[0], &out[2]);
        swap_u16(&out[1], &out[3]);
    }
}

__device__ __forceinline__ void build_solution(u16* out, const Heap* h, u32 left, u32 right)
{
    build_solution_stage2(&out[0], h, left);
    build_solution_stage2(&out[4], h, right);
    if (!tree_cmp4(&out[0], &out[4])) {
        swap_u16(&out[0], &out[4]);
        swap_u16(&out[1], &out[5]);
        swap_u16(&out[2], &out[6]);
        swap_u16(&out[3], &out[7]);
    }
}

/*
 * STAGE 1 joins stage-1 data into stage-2 lists.
 * STAGE 2 joins stage-2 data into stage-3 lists.
 * STAGE 3 joins stage-3 data and emits solutions.
 */
/* The scratch table lives in shared memory and is passed in explicitly. */
template <int STAGE>
__device__ __forceinline__ void match_stage_impl(
    Heap* h,
    const u64* in_data, const u32* in_count,
    u32* out_idx, u64* out_data, u32* out_count,
    u32* sol_count, u16* sols,
    FineScratch* fs, u32 warp, u32 lane)
{
    u32 pair;
    for (pair = warp; pair < (NUM_COARSE / 2u + 1u); pair += MATCH_WARPS) {
        u32 b = pair;
        u32 c = (NUM_COARSE - b) & (NUM_COARSE - 1u);

        if (b == c) {
            /* Self-pair bucket (b=0 or b=128).  A single lane reproduces the
             * CPU order: insert the current item, then pair it with every
             * item already in its complementary fine bucket. */
            if (lane == 0) {
                u32 i;
                for (i = 0; i < NUM_FINE; i++) {
                    fs->counts[i] = 0;
                }
                u32 n = in_count[c];
                if (n > COARSE_ITEMS) n = COARSE_ITEMS;
                u64 carry = (b != 0u) ? 1ULL : 0ULL;
                for (u32 j = 0; j < n; j++) {
                    /* CPU order: the scratch entry stores the raw data value.
                     * CARRY applies only to the item being scanned. */
                    u64 raw = in_data[c * COARSE_ITEMS + j];
                    u64 value = raw + carry;
                    u32 fine = (u32)(raw & (NUM_FINE - 1u));
                    u32 pos = fs->counts[fine];
                    if (pos >= FINE_ITEMS) {
                        continue;
                    }
                    fs->counts[fine] = pos + 1u;
                    fs->items[fine * FINE_ITEMS + pos] = (u16)j;

                    u32 match_fine = (u32)(value & (NUM_FINE - 1u));
                    u32 cpl_fine = (NUM_FINE - match_fine) & (NUM_FINE - 1u);
                    u32 cpl_n = fs->counts[cpl_fine];
                    if (cpl_n > FINE_ITEMS) cpl_n = FINE_ITEMS;
                    for (u32 k = 0; k < cpl_n; k++) {
                        u32 cpl = fs->items[cpl_fine * FINE_ITEMS + k];
                        u64 sum = value + in_data[c * COARSE_ITEMS + cpl];
                        sum >>= 7;
                        if (STAGE == 3) {
                            if ((sum & 0x7fffULL) == 0ULL) {
                                u32 slot = atomicAdd(sol_count, 1u);
                                if (slot < MAX_SOLS) {
                                    u32 left = h->s3_idx[b * COARSE_ITEMS + j];
                                    u32 right = h->s3_idx[c * COARSE_ITEMS + cpl];
                                    build_solution(&sols[slot * 8u], h, left, right);
                                }
                            }
                        } else {
                            u32 bucket2 = (u32)(sum & (NUM_COARSE - 1u));
                            u64 data2 = sum >> 8;
                            u32 at = atomicAdd(&out_count[bucket2], 1u);
                            if (at < COARSE_ITEMS) {
                                out_idx[bucket2 * COARSE_ITEMS + at] =
                                    (j << 17) | (cpl << 8) | b;
                                out_data[bucket2 * COARSE_ITEMS + at] = data2;
                            }
                        }
                    }
                }
            }
            __syncwarp();
            continue;
        }

        /* b != c: all lanes build the fine table from bucket c, then scan b. */
        {
            u32 i;
            for (i = lane; i < NUM_FINE; i += 32u) {
                fs->counts[i] = 0;
            }
            __syncwarp();

            u32 n_c = in_count[c];
            if (n_c > COARSE_ITEMS) n_c = COARSE_ITEMS;
            for (u32 j = lane; j < n_c; j += 32u) {
                u64 value = in_data[c * COARSE_ITEMS + j];
                u32 fine = (u32)(value & (NUM_FINE - 1u));
                u32 pos = atomicAdd(&fs->counts[fine], 1u);
                if (pos < FINE_ITEMS) {
                    fs->items[fine * FINE_ITEMS + pos] = (u16)j;
                }
            }
            __syncwarp();

            u32 n_b = in_count[b];
            if (n_b > COARSE_ITEMS) n_b = COARSE_ITEMS;
            u64 carry = (b != 0u) ? 1ULL : 0ULL;
            for (u32 j = lane; j < n_b; j += 32u) {
                u64 value = in_data[b * COARSE_ITEMS + j] + carry;
                u32 fine = (u32)(value & (NUM_FINE - 1u));
                u32 cpl_fine = (NUM_FINE - fine) & (NUM_FINE - 1u);
                u32 cpl_n = fs->counts[cpl_fine];
                if (cpl_n > FINE_ITEMS) cpl_n = FINE_ITEMS;
                for (u32 k = 0; k < cpl_n; k++) {
                    u32 cpl = fs->items[cpl_fine * FINE_ITEMS + k];
                    u64 sum = value + in_data[c * COARSE_ITEMS + cpl];
                    sum >>= 7;
                    if (STAGE == 3) {
                        if ((sum & 0x7fffULL) == 0ULL) {
                            u32 slot = atomicAdd(sol_count, 1u);
                            if (slot < MAX_SOLS) {
                                u32 left = h->s3_idx[b * COARSE_ITEMS + j];
                                u32 right = h->s3_idx[c * COARSE_ITEMS + cpl];
                                build_solution(&sols[slot * 8u], h, left, right);
                            }
                        }
                    } else {
                        u32 bucket2 = (u32)(sum & (NUM_COARSE - 1u));
                        u64 data2 = sum >> 8;
                        u32 at = atomicAdd(&out_count[bucket2], 1u);
                        if (at < COARSE_ITEMS) {
                            out_idx[bucket2 * COARSE_ITEMS + at] =
                                (j << 17) | (cpl << 8) | b;
                            out_data[bucket2 * COARSE_ITEMS + at] = data2;
                        }
                    }
                }
            }
            __syncwarp();
        }
    }
}

/* ------------------------------------------------------------------ */
/* BLAKE2b-256-4 and Tor's effort test.                                */
/* ------------------------------------------------------------------ */

__device__ __constant__ u8 b2_sigma[12][16] = {
    { 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15},
    {14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3},
    {11,  8, 12,  0,  5,  2, 15, 13, 10, 14,  3,  6,  7,  1,  9,  4},
    { 7,  9,  3,  1, 13, 12, 11, 14,  2,  6,  5, 10,  4,  0, 15,  8},
    { 9,  0,  5,  7,  2,  4, 10, 15, 14,  1, 11, 12,  6,  8,  3, 13},
    { 2, 12,  6, 10,  0, 11,  8,  3,  4, 13,  7,  5, 15, 14,  1,  9},
    {12,  5,  1, 15, 14, 13,  4, 10,  0,  7,  6,  3,  9,  2,  8, 11},
    {13, 11,  7, 14, 12,  1,  3,  9,  5,  0, 15,  4,  8,  6,  2, 10},
    { 6, 15, 14,  9, 11,  3,  0,  8, 12,  2, 13,  7,  1,  4, 10,  5},
    {10,  2,  8,  4,  7,  6,  1,  5, 15, 11,  9, 14,  3, 12, 13,  0},
    { 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15},
    {14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3}
};

__device__ __forceinline__ void b2_g(u64* v, u32 a, u32 b, u32 c, u32 d, u64 x, u64 y)
{
    v[a] = v[a] + v[b] + x;
    v[d] = rotl64(v[d] ^ v[a], 32);
    v[c] = v[c] + v[d];
    v[b] = rotl64(v[b] ^ v[c], 40);   /* ROTR 24 */
    v[a] = v[a] + v[b] + y;
    v[d] = rotl64(v[d] ^ v[a], 48);   /* ROTR 16 */
    v[c] = v[c] + v[d];
    v[b] = rotl64(v[b] ^ v[c], 1);    /* ROTR 63 */
}

__device__ __noinline__ void blake2b_compress(u64 h[8], const u8* block,
                                               u32 t0, u32 t1, int last)
{
    static const u64 iv[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    u64 m[16];
    u64 v[16];
    u32 i, r;

    for (i = 0; i < 16u; i++) {
        const u8* p = block + i * 8u;
        m[i] = (u64)p[0] | ((u64)p[1] << 8) | ((u64)p[2] << 16) |
               ((u64)p[3] << 24) | ((u64)p[4] << 32) | ((u64)p[5] << 40) |
               ((u64)p[6] << 48) | ((u64)p[7] << 56);
    }
    for (i = 0; i < 8u; i++) {
        v[i] = h[i];
        v[i + 8u] = iv[i];
    }
    v[12] ^= (u64)t0;
    v[13] ^= (u64)t1;
    if (last) {
        v[14] ^= 0xffffffffffffffffULL;
    }
    for (r = 0; r < 12u; r++) {
        const u8* s = b2_sigma[r];
        b2_g(v, 0, 4,  8, 12, m[s[0]],  m[s[1]]);
        b2_g(v, 1, 5,  9, 13, m[s[2]],  m[s[3]]);
        b2_g(v, 2, 6, 10, 14, m[s[4]],  m[s[5]]);
        b2_g(v, 3, 7, 11, 15, m[s[6]],  m[s[7]]);
        b2_g(v, 0, 5, 10, 15, m[s[8]],  m[s[9]]);
        b2_g(v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        b2_g(v, 2, 7,  8, 13, m[s[12]], m[s[13]]);
        b2_g(v, 3, 4,  9, 14, m[s[14]], m[s[15]]);
    }
    for (i = 0; i < 8u; i++) {
        h[i] ^= v[i] ^ v[i + 8u];
    }
}

/*
 * Tor's BLAKE2b(C || N || E || S) with a 4-byte digest.  Challenge bytes are
 * prefix[0..79] || nonce[0..15] || big-endian effort[0..3], then the 16-byte
 * solution.  The whole 116-byte message fits in one BLAKE2b block.
 *
 * Returns the big-endian 32-bit value Tor multiplies by the effort.
 */
__device__ __noinline__ u32 tor_effort_value(
    const u8* prefix, const u8* nonce, u32 effort, const u16* idx)
{
    u8 msg[128];
    u64 h[8];
    u32 i;
    for (i = 0; i < 128u; i++) {
        msg[i] = 0;
    }
    for (i = 0; i < 80u; i++) {
        msg[i] = prefix[i];
    }
    for (i = 0; i < 16u; i++) {
        msg[80u + i] = nonce[i];
    }
    msg[96] = (u8)(effort >> 24);
    msg[97] = (u8)(effort >> 16);
    msg[98] = (u8)(effort >> 8);
    msg[99] = (u8)effort;
    for (i = 0; i < 8u; i++) {
        msg[100u + i * 2u] = (u8)(idx[i] & 0xffu);
        msg[101u + i * 2u] = (u8)(idx[i] >> 8);
    }

    h[0] = 0x6a09e667f3bcc908ULL;
    h[1] = 0xbb67ae8584caa73bULL;
    h[2] = 0x3c6ef372fe94f82bULL;
    h[3] = 0xa54ff53a5f1d36f1ULL;
    h[4] = 0x510e527fade682d1ULL;
    h[5] = 0x9b05688c2b3e6c1fULL;
    h[6] = 0x1f83d9abfb41bd6bULL;
    h[7] = 0x5be0cd19137e2179ULL;
    /* digest_length=4, fanout=1, depth=1, key_length=0 */
    h[0] ^= 0x0000000001010004ULL;

    blake2b_compress(h, msg, 116u, 0u, 1);

    /* h[0] is the first digest word in little-endian; Tor reads the four
     * bytes as a big-endian integer (get_uint32 then tor_htonl). */
    {
        u32 w = (u32)h[0];
        return ((w & 0xffu) << 24) | ((w & 0xff00u) << 8) |
               ((w >> 8) & 0xff00u) | ((w >> 24) & 0xffu);
    }
}

/* ------------------------------------------------------------------ */
/* One full Equi-X solve (all threads in the block participate).       */
/* ------------------------------------------------------------------ */

__device__ __forceinline__ void solve_one(
    const u64* sprog, u32 code_size,
    u64 k0, u64 k1, u64 k2, u64 k3,
    const u64* hashes,
    Heap* h, FineScratch* fine, u32* sol_count, u16* sols)
{
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 i;

    if (tid == 0) {
        *sol_count = 0;
    }

    for (i = tid; i < NUM_COARSE; i += blockDim.x) {
        h->c1[i] = 0;
    }
    __syncthreads();

    /* Stage 0: hash all 2^16 inputs into 256 coarse buckets. */
    for (u32 index = tid; index < INDEX_SPACE; index += blockDim.x) {
        u64 value = (hashes != 0)
            ? hashes[index]
            : hashx_eval(sprog, code_size, k0, k1, k2, k3, index);
        u32 bucket = (u32)(value & (NUM_COARSE - 1u));
        u32 at = atomicAdd(&h->c1[bucket], 1u);
        if (at < COARSE_ITEMS) {
            h->s1_idx[bucket * COARSE_ITEMS + at] = (u16)index;
            h->s1_data[bucket * COARSE_ITEMS + at] = value >> 8;
        }
    }
    __syncthreads();

    for (i = tid; i < NUM_COARSE; i += blockDim.x) {
        h->c2[i] = 0;
    }
    __syncthreads();

    if (warp < MATCH_WARPS) {
        match_stage_impl<1>(
            h, h->s1_data, h->c1,
            h->s2_idx, h->s2_data, h->c2,
            sol_count, sols, &fine[warp], warp, lane);
    }
    __syncthreads();

    for (i = tid; i < NUM_COARSE; i += blockDim.x) {
        h->c3[i] = 0;
    }
    __syncthreads();

    if (warp < MATCH_WARPS) {
        match_stage_impl<2>(
            h, h->s2_data, h->c2,
            h->s3_idx, h->s3_data, h->c3,
            sol_count, sols, &fine[warp], warp, lane);
    }
    __syncthreads();

    if (warp < MATCH_WARPS) {
        match_stage_impl<3>(
            h, h->s3_data, h->c3,
            h->s3_idx, h->s3_data, h->c3,
            sol_count, sols, &fine[warp], warp, lane);
    }
    __syncthreads();
}

/* ------------------------------------------------------------------ */
/* Generic solve kernel.                                               */
/* ------------------------------------------------------------------ */

extern "C" __global__ void equix_solve_kernel(
    u64 keys_ptr, u64 prog_ptr, u64 work_ptr, u64 results_ptr, u32 num_jobs)
{
    extern __shared__ __align__(16) u8 smem[];
    u64* sprog = (u64*)smem;
    FineScratch* fine = (FineScratch*)(smem + SMEM_PROG_BYTES);
    const u64* keys = (const u64*)keys_ptr;
    const u64* progs = (const u64*)prog_ptr;
    Heap* heaps = (Heap*)work_ptr;
    EquixResult* results = (EquixResult*)results_ptr;
    u32 tid = threadIdx.x;
    u32 i;

    for (u32 job = blockIdx.x; job < num_jobs; job += gridDim.x) {
        for (i = tid; i < 512u; i += blockDim.x) {
            sprog[i] = progs[(u64)job * 512u + i];
        }
        __syncthreads();

        u64 k0 = keys[(u64)job * 4u + 0u];
        u64 k1 = keys[(u64)job * 4u + 1u];
        u64 k2 = keys[(u64)job * 4u + 2u];
        u64 k3 = keys[(u64)job * 4u + 3u];
        Heap* h = &heaps[blockIdx.x];
        EquixResult* r = &results[job];

        solve_one(sprog, 512u, k0, k1, k2, k3, 0, h, fine,
                  &r->count, &r->idx[0][0]);
        __syncthreads();
    }
}

/* ------------------------------------------------------------------ */
/* Tor hs_pow_solve()-style kernel.                                    */
/* ------------------------------------------------------------------ */

extern "C" __global__ void equix_tor_kernel(
    u64 keys_ptr, u64 prog_ptr, u64 nonces_ptr, u64 prefix_ptr,
    u64 work_ptr, u64 hit_ptr, u64 stop_ptr,
    u32 num_jobs, u32 effort)
{
    extern __shared__ __align__(16) u8 smem[];
    __shared__ u32 s_stop;
    u64* sprog = (u64*)smem;
    FineScratch* fine = (FineScratch*)(smem + SMEM_PROG_BYTES);
    u32* sol_count = (u32*)(smem + SMEM_SOL_COUNT_OFF);
    u16* sols = (u16*)(smem + SMEM_SOLS_OFF);

    const u64* keys = (const u64*)keys_ptr;
    const u64* progs = (const u64*)prog_ptr;
    const u8* nonces = (const u8*)nonces_ptr;
    const u8* prefix = (const u8*)prefix_ptr;
    Heap* heaps = (Heap*)work_ptr;
    TorHit* hit = (TorHit*)hit_ptr;
    volatile u32* stop = (volatile u32*)stop_ptr;

    u32 tid = threadIdx.x;
    u32 i;

    for (u32 job = blockIdx.x; job < num_jobs; job += gridDim.x) {
        if (tid == 0) {
            s_stop = *stop;
        }
        __syncthreads();
        if (s_stop) {
            break;
        }

        for (i = tid; i < 512u; i += blockDim.x) {
            sprog[i] = progs[(u64)job * 512u + i];
        }
        __syncthreads();

        u64 k0 = keys[(u64)job * 4u + 0u];
        u64 k1 = keys[(u64)job * 4u + 1u];
        u64 k2 = keys[(u64)job * 4u + 2u];
        u64 k3 = keys[(u64)job * 4u + 3u];
        Heap* h = &heaps[blockIdx.x];

        solve_one(sprog, 512u, k0, k1, k2, k3, 0, h, fine,
                  sol_count, sols);
        __syncthreads();

        if (tid == 0) {
            u32 n = *sol_count;
            if (n > MAX_SOLS) n = MAX_SOLS;
            const u8* nonce = nonces + (u64)job * 16u;
            for (u32 s = 0; s < n; s++) {
                u32 rnd = tor_effort_value(prefix, nonce, effort, &sols[s * 8u]);
                u64 product = (u64)rnd * (u64)effort;
                if (product <= 0xffffffffULL) {
                    if (atomicCAS(&hit->found, 0u, 1u) == 0u) {
                        hit->job = job;
                        hit->pad = 0;
                        for (i = 0; i < 8u; i++) {
                            hit->idx[i] = sols[s * 8u + i];
                        }
                        for (i = 0; i < 16u; i++) {
                            hit->nonce[i] = nonce[i];
                        }
                        __threadfence();
                        *stop = 1u;
                    }
                    break;
                }
            }
        }
        __syncthreads();
    }
}

/* ------------------------------------------------------------------ */
/* Reduce precomputed HashX values (from the C-emitted PTX JIT).       */
/* ------------------------------------------------------------------ */

extern "C" __global__ void equix_from_hashes_kernel(
    u64 hashes_ptr, u64 work_ptr, u64 results_ptr,
    u32 num_jobs, u32 hash_jobs)
{
    extern __shared__ __align__(16) u8 smem[];
    FineScratch* fine = (FineScratch*)(smem + SMEM_PROG_BYTES);
    Heap* heaps = (Heap*)work_ptr;
    EquixResult* results = (EquixResult*)results_ptr;
    const u64* all_hashes = (const u64*)hashes_ptr;

    for (u32 job = blockIdx.x; job < num_jobs; job += gridDim.x) {
        u32 hj = (hash_jobs == 1u) ? 0u : (job % hash_jobs);
        const u64* hashes = all_hashes + (u64)hj * INDEX_SPACE;
        EquixResult* r = &results[job];
        Heap* h = &heaps[blockIdx.x];
        solve_one(0, 0u, 0, 0, 0, 0, hashes, h, fine,
                  &r->count, &r->idx[0][0]);
        __syncthreads();
    }
}
