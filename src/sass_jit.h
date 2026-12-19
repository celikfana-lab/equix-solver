#ifndef EQUIX_SASS_JIT_H
#define EQUIX_SASS_JIT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Emit a complete SM75 cubin for the program-specialized HashX kernel
 * described by prog[].  This is the direct SASS path: no PTX is produced
 * and the CUDA driver does not run ptxas.  The returned buffer is a
 * malloc'd cubin image and must be freed with equix_hashx_sass_free().
 *
 * The synthesized entry point is
 *
 *   equix_hashx_jit(u64 k0, u64 k1, u64 k2, u64 k3,
 *                   u64 out_ptr, u32 start, u32 count)
 *
 * and has the same semantics as equix_hashx_ptx_generate().  keys[] is
 * accepted for API symmetry; the keys are kernel parameters, not baked
 * into the cubin.
 */
char *equix_hashx_sass_generate(const uint64_t keys[4],
                                const uint64_t prog[512],
                                size_t *out_len);
void equix_hashx_sass_free(char *cubin);

#ifdef __cplusplus
}
#endif

#endif
