#ifndef EQUIX_HASHX_JIT_H
#define EQUIX_HASHX_JIT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Emit a complete PTX module whose only entry point is
 *
 *   equix_hashx_jit(u64 k0, u64 k1, u64 k2, u64 k3,
 *                   u64 out_ptr, u32 start, u32 count)
 *
 * For each i in [0, count), thread i computes H_{seed}(start + i) with the
 * 512-instruction HashX program unrolled into real registers and stores the
 * 64-bit little-endian value at out_ptr[i].  The CUDA driver JITs the PTX.
 *
 * prog[] uses the packed format exported by native/equix_shim.c:
 *   op = bits 0..7, dst = 8..10, src = 11..13, imm32 = 14..45.
 *
 * Returns a malloc'd NUL-terminated string, or NULL on error.  Free with
 * equix_hashx_ptx_free().
 */
char *equix_hashx_ptx_generate(const uint64_t keys[4],
                               const uint64_t prog[512],
                               size_t *out_len);
void equix_hashx_ptx_free(char *ptx);

#ifdef __cplusplus
}
#endif

#endif
