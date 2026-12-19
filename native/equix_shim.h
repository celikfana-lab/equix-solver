#ifndef EQUIX_SHIM_H
#define EQUIX_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ex_ref_ctx ex_ref_ctx;

ex_ref_ctx *ex_ref_alloc(void);
void ex_ref_free(ex_ref_ctx *ctx);
int ex_ref_solve(ex_ref_ctx *ctx, const void *challenge,
                 size_t challenge_size, uint16_t out[8][8], uint32_t *count,
                 uint32_t *flags);
int ex_ref_verify(ex_ref_ctx *ctx, const void *challenge,
                  size_t challenge_size, const uint16_t idx[8]);
int ex_ref_export(ex_ref_ctx *ctx, const void *challenge,
                  size_t challenge_size, uint64_t keys[4],
                  uint64_t prog[512], uint32_t *count);
int ex_ref_hashx(ex_ref_ctx *ctx, const void *seed, size_t seed_size,
                 uint64_t input, uint8_t out[8]);
int ex_ref_hashx_table(ex_ref_ctx *ctx, const void *seed, size_t seed_size,
                       uint64_t out[65536]);
uint32_t ex_ref_program_size(ex_ref_ctx *ctx);

/* Unkeyed BLAKE2b with digest length 4 (Tor's PoW hash). */
int ex_ref_blake2b4(const void *data, size_t len, uint8_t out[4]);

#ifdef __cplusplus
}
#endif

#endif
