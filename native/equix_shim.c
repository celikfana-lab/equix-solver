/*
 * equix_shim.c -- flat C ABI around Tor's EquiX/HashX reference code.
 *
 * The Python package uses this library as its CPU oracle, its verifier and
 * (for the GPU interpreter path) as the producer of HashX programs and keys.
 * It is deliberately small: every function is a thin wrapper over the
 * unmodified Tor sources in third_party/tor_equix.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "equix.h"
#include "../third_party/tor_equix/hashx/src/context.h"

typedef struct ex_ref_ctx {
    equix_ctx* equix;
    hashx_ctx* hashx;
} ex_ref_ctx;

ex_ref_ctx* ex_ref_alloc(void)
{
    ex_ref_ctx* ctx = (ex_ref_ctx*)calloc(1, sizeof(*ctx));
    if (ctx == NULL) {
        return NULL;
    }
    ctx->equix = equix_alloc(EQUIX_CTX_SOLVE | EQUIX_CTX_TRY_COMPILE);
    ctx->hashx = hashx_alloc(HASHX_TYPE_INTERPRETED);
    if (ctx->equix == NULL || ctx->hashx == NULL) {
        if (ctx->equix != NULL) {
            equix_free(ctx->equix);
        }
        if (ctx->hashx != NULL) {
            hashx_free(ctx->hashx);
        }
        free(ctx);
        return NULL;
    }
    return ctx;
}

void ex_ref_free(ex_ref_ctx* ctx)
{
    if (ctx != NULL) {
        equix_free(ctx->equix);
        hashx_free(ctx->hashx);
        free(ctx);
    }
}

int ex_ref_solve(ex_ref_ctx* ctx, const void* challenge, size_t challenge_size,
                 uint16_t out[EQUIX_MAX_SOLS][EQUIX_NUM_IDX], uint32_t* count,
                 uint32_t* flags)
{
    equix_solutions_buffer buffer;
    equix_result result;

    if (ctx == NULL || count == NULL || flags == NULL) {
        return -1000;
    }
    memset(&buffer, 0, sizeof(buffer));
    result = equix_solve(ctx->equix, challenge, challenge_size, &buffer);
    if (result == EQUIX_OK) {
        uint32_t i;
        uint32_t n = buffer.count;
        if (n > EQUIX_MAX_SOLS) {
            n = EQUIX_MAX_SOLS;
        }
        *count = n;
        *flags = (uint32_t)buffer.flags;
        for (i = 0; i < n; i++) {
            memcpy(out[i], buffer.sols[i].idx, sizeof(buffer.sols[i].idx));
        }
    } else {
        *count = 0;
        *flags = 0;
    }
    return (int)result;
}

int ex_ref_verify(ex_ref_ctx* ctx, const void* challenge, size_t challenge_size,
                  const uint16_t idx[EQUIX_NUM_IDX])
{
    equix_solution solution;
    if (ctx == NULL || idx == NULL) {
        return -1000;
    }
    memcpy(solution.idx, idx, sizeof(solution.idx));
    return (int)equix_verify(ctx->equix, challenge, challenge_size, &solution);
}

/*
 * Build the HashX function for a challenge and export the two things the GPU
 * interpreter needs: the SipHash key state and the 512-instruction program.
 *
 * Each instruction is packed into one uint64_t:
 *   bits  0..7   opcode
 *   bits  8..10  dst
 *   bits 11..13  src
 *   bits 14..45  imm32
 * The op_par field is scheduler metadata and is not used by execution.
 *
 * Returns 0 on success, 1 if HashX rejected the seed, 2 on a bad argument.
 */
int ex_ref_export(ex_ref_ctx* ctx, const void* challenge, size_t challenge_size,
                  uint64_t keys[4], uint64_t prog[512], uint32_t* count)
{
    hashx_result result;
    size_t i;
    size_t n;

    if (ctx == NULL || keys == NULL || prog == NULL || count == NULL) {
        return 2;
    }
    result = hashx_make(ctx->hashx, challenge, challenge_size);
    if (result == HASHX_FAIL_SEED) {
        *count = 0;
        return 1;
    }
    if (result != HASHX_OK) {
        *count = 0;
        return 3;
    }

    keys[0] = ctx->hashx->keys.v0;
    keys[1] = ctx->hashx->keys.v1;
    keys[2] = ctx->hashx->keys.v2;
    keys[3] = ctx->hashx->keys.v3;

    n = ctx->hashx->program.code_size;
    if (n > 512) {
        n = 512;
    }
    for (i = 0; i < 512; i++) {
        prog[i] = 0;
    }
    for (i = 0; i < n; i++) {
        const instruction* in = &ctx->hashx->program.code[i];
        uint32_t dst = in->dst < 0 ? 0u : (uint32_t)in->dst;
        uint32_t src = in->src < 0 ? 0u : (uint32_t)in->src;
        prog[i] = ((uint64_t)(uint32_t)in->opcode) |
                  (((uint64_t)dst & 7u) << 8) |
                  (((uint64_t)src & 7u) << 11) |
                  ((uint64_t)in->imm32 << 14);
    }
    *count = (uint32_t)n;
    return 0;
}

/* Execute one HashX input on the CPU. Used by tests and by the benchmark. */
int ex_ref_hashx(ex_ref_ctx* ctx, const void* seed, size_t seed_size,
                 uint64_t input, uint8_t out[HASHX_SIZE])
{
    hashx_result result;
    if (ctx == NULL || out == NULL) {
        return 2;
    }
    result = hashx_make(ctx->hashx, seed, seed_size);
    if (result != HASHX_OK) {
        return 1;
    }
    result = hashx_exec(ctx->hashx, input, out);
    return result == HASHX_OK ? 0 : 3;
}

/* Number of hash instructions in the exported program, for diagnostics. */
uint32_t ex_ref_program_size(ex_ref_ctx* ctx)
{
    return ctx == NULL ? 0u : (uint32_t)ctx->hashx->program.code_size;
}

/* Compute all 2^16 HashX values for one seed on the CPU.  Used by the
 * stream debug mode to compare the JIT table entry-for-entry. */
int ex_ref_hashx_table(ex_ref_ctx* ctx, const void* seed, size_t seed_size,
                       uint64_t out[65536])
{
    hashx_result result;
    uint32_t i;

    if (ctx == NULL || out == NULL) {
        return 2;
    }
    result = hashx_make(ctx->hashx, seed, seed_size);
    if (result != HASHX_OK) {
        return 1;
    }
    for (i = 0; i < 65536u; i++) {
        uint8_t hash[8];
        result = hashx_exec(ctx->hashx, (uint64_t)i, hash);
        if (result != HASHX_OK) {
            return 3;
        }
        memcpy(&out[i], hash, 8);
    }
    return 0;
}

/* Unkeyed BLAKE2b with a 4-byte digest, used by Tor's PoW effort test. */
int ex_ref_blake2b4(const void* data, size_t len, uint8_t out[4])
{
    blake2b_param param;
    blake2b_state state;

    if (out == NULL || (data == NULL && len != 0)) {
        return 1;
    }
    memset(&param, 0, sizeof(param));
    param.digest_length = 4;
    param.key_length = 0;
    param.fanout = 1;
    param.depth = 1;
    if (hashx_blake2b_init_param(&state, &param) != 0) {
        return 2;
    }
    if (hashx_blake2b_update(&state, data, len) != 0) {
        return 3;
    }
    if (hashx_blake2b_final(&state, out, 4) != 0) {
        return 4;
    }
    return 0;
}
