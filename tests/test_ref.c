/* CPU-side unit tests for the Tor reference shim and the C PTX emitter. */

#include "../native/equix_shim.h"
#include "../src/hashx_jit.h"
#include "../src/sass_jit.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond)                                                           \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            failures++;                                                       \
        }                                                                     \
    } while (0)

static int has_solution(uint16_t out[8][8], uint32_t count,
                        const uint16_t want[8])
{
    for (uint32_t i = 0; i < count && i < 8; i++) {
        if (memcmp(out[i], want, 16) == 0) {
            return 1;
        }
    }
    return 0;
}

int main(void)
{
    ex_ref_ctx *ctx = ex_ref_alloc();
    CHECK(ctx != NULL);
    if (ctx == NULL) {
        return 1;
    }

    {
        const char *ch = "01234567890123456789";
        uint16_t out[8][8];
        uint32_t count = 0, flags = 0;
        const uint16_t s0[8] = {0x4803, 0x6775, 0xc5c9, 0xd1b0,
                                0x1bc3, 0xe4f6, 0x4027, 0xf5ad};
        const uint16_t s1[8] = {0x5a8a, 0x9542, 0xef99, 0xf0b9,
                                0x4905, 0x4e29, 0x2da5, 0xfbd5};
        int rc = ex_ref_solve(ctx, ch, strlen(ch), out, &count, &flags);
        CHECK(rc == 0);
        CHECK(count == 5);
        CHECK(has_solution(out, count, s0));
        CHECK(has_solution(out, count, s1));
        for (uint32_t i = 0; i < count; i++) {
            CHECK(ex_ref_verify(ctx, ch, strlen(ch), out[i]) == 0);
        }
    }

    {
        const char *ch = "a";
        uint16_t out[8][8];
        uint32_t count = 0, flags = 0;
        const uint16_t want[8] = {0x2227, 0xa173, 0x365a, 0xb47d,
                                  0x1bb2, 0xa077, 0x0d5e, 0xf25f};
        int rc = ex_ref_solve(ctx, ch, strlen(ch), out, &count, &flags);
        CHECK(rc == 0);
        CHECK(count == 3);
        CHECK(has_solution(out, count, want));
    }

    {
        const char *ch = "a";
        uint64_t keys[4], prog[512];
        uint32_t n = 0;
        uint8_t h0[8], h1[8];
        CHECK(ex_ref_export(ctx, ch, strlen(ch), keys, prog, &n) == 0);
        CHECK(n == 512);
        CHECK(ex_ref_hashx(ctx, ch, strlen(ch), 123, h0) == 0);
        CHECK(ex_ref_hashx(ctx, ch, strlen(ch), 123, h1) == 0);
        CHECK(memcmp(h0, h1, 8) == 0);

        size_t ptx_len = 0;
        char *ptx = equix_hashx_ptx_generate(keys, prog, &ptx_len);
        CHECK(ptx != NULL);
        if (ptx != NULL) {
            CHECK(ptx_len > 1000);
            CHECK(strstr(ptx, ".entry equix_hashx_jit") != NULL);
            CHECK(strstr(ptx, "BB_TGT_") != NULL);
            CHECK(strstr(ptx, "st.global.u64") != NULL);
            equix_hashx_ptx_free(ptx);
        }

        size_t cubin_len = 0;
        char *cubin = equix_hashx_sass_generate(keys, prog, &cubin_len);
        CHECK(cubin != NULL);
        if (cubin != NULL) {
            CHECK(cubin_len > 1000);
            CHECK((unsigned char)cubin[0] == 0x7f);
            CHECK(memcmp(cubin + 1, "ELF", 3) == 0);
            equix_hashx_sass_free(cubin);
        }
    }

    {
        uint8_t d[4];
        const uint8_t abc[4] = {0x63, 0x90, 0x62, 0x48};
        const uint8_t empty[4] = {0x12, 0x71, 0xcf, 0x25};
        CHECK(ex_ref_blake2b4("abc", 3, d) == 0);
        CHECK(memcmp(d, abc, 4) == 0);
        CHECK(ex_ref_blake2b4("", 0, d) == 0);
        CHECK(memcmp(d, empty, 4) == 0);
    }

    ex_ref_free(ctx);
    if (failures != 0) {
        fprintf(stderr, "%d reference test(s) failed\n", failures);
        return 1;
    }
    printf("reference shim + C PTX emitter: ok\n");
    return 0;
}
