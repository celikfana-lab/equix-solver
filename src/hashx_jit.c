/*
 * hashx_jit.c -- C emitter for a program-specialized HashX PTX kernel.
 *
 * This is the JIT side of the Equi-X solver: for one fixed challenge the
 * 512-instruction HashX program is constant, so it is emitted as straight
 * line PTX with r[0..7] as real 64-bit registers.  The CUDA driver consumes
 * the PTX directly (cuModuleLoadData), just like anubis-solver's C PTX JIT.
 * There is no CUDA C and no NVRTC in this path.
 *
 * The kernel emits HashX values for all 65536 inputs; the precompiled Equi-X
 * reducer kernel then performs the bucket joins.
 */

#include "hashx_jit.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char *p;
    size_t len;
    size_t cap;
    int oom;
} sb;

static void sb_grow(sb *b, size_t need)
{
    size_t cap;
    char *p;
    if (b->oom) {
        return;
    }
    if (b->len + need + 1 <= b->cap) {
        return;
    }
    cap = b->cap ? b->cap : 65536u;
    while (cap < b->len + need + 1) {
        cap *= 2u;
    }
    p = (char *)realloc(b->p, cap);
    if (p == NULL) {
        b->oom = 1;
        return;
    }
    b->p = p;
    b->cap = cap;
}

static void sb_puts(sb *b, const char *s)
{
    size_t n = strlen(s);
    sb_grow(b, n);
    if (b->oom) {
        return;
    }
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = '\0';
}

static void sb_printf(sb *b, const char *fmt, ...)
{
    va_list ap, ap2;
    int n;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) {
        b->oom = 1;
        va_end(ap2);
        return;
    }
    sb_grow(b, (size_t)n);
    if (b->oom) {
        va_end(ap2);
        return;
    }
    (void)vsnprintf(b->p + b->len, (size_t)n + 1, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)n;
}

static uint64_t sext64(uint32_t imm)
{
    return (uint64_t)(int64_t)(int32_t)imm;
}

static void sipround(sb *e)
{
    static const char *const v[4] = { "%v0", "%v1", "%v2", "%v3" };

#define ROTL(dst, n)                                                          \
    do {                                                                      \
        sb_printf(e, "    shl.b64 %%ta, %s, %d;\n", (dst), (n));              \
        sb_printf(e, "    shr.u64 %%tb, %s, %d;\n", (dst), 64 - (n));         \
        sb_printf(e, "    or.b64 %s, %%ta, %%tb;\n", (dst));                  \
    } while (0)

    sb_printf(e, "    add.u64 %s, %s, %s;\n", v[0], v[0], v[1]);
    sb_printf(e, "    add.u64 %s, %s, %s;\n", v[2], v[2], v[3]);
    ROTL(v[1], 13);
    ROTL(v[3], 16);
    sb_printf(e, "    xor.b64 %s, %s, %s;\n", v[1], v[1], v[0]);
    sb_printf(e, "    xor.b64 %s, %s, %s;\n", v[3], v[3], v[2]);
    ROTL(v[0], 32);
    sb_printf(e, "    add.u64 %s, %s, %s;\n", v[2], v[2], v[1]);
    sb_printf(e, "    add.u64 %s, %s, %s;\n", v[0], v[0], v[3]);
    ROTL(v[1], 17);
    ROTL(v[3], 21);
    sb_printf(e, "    xor.b64 %s, %s, %s;\n", v[1], v[1], v[2]);
    sb_printf(e, "    xor.b64 %s, %s, %s;\n", v[3], v[3], v[0]);
    ROTL(v[2], 32);
#undef ROTL
}

static int emit_op(sb *e, uint32_t op, uint32_t dst, uint32_t src,
                   uint32_t imm32)
{
    char d[8], s[8];
    uint32_t sh;
    snprintf(d, sizeof(d), "%%r%u", dst & 7u);
    snprintf(s, sizeof(s), "%%r%u", src & 7u);

    switch (op) {
    case 0: /* UMULH_R */
        sb_printf(e, "    mul.hi.u64 %s, %s, %s;\n", d, d, s);
        sb_printf(e, "    cvt.u32.u64 %%res, %s;\n", d);
        return 0;
    case 1: /* SMULH_R */
        sb_printf(e, "    mul.hi.s64 %s, %s, %s;\n", d, d, s);
        sb_printf(e, "    cvt.u32.u64 %%res, %s;\n", d);
        return 0;
    case 2: /* MUL_R */
        sb_printf(e, "    mul.lo.u64 %s, %s, %s;\n", d, d, s);
        return 0;
    case 3: /* SUB_R */
        sb_printf(e, "    sub.u64 %s, %s, %s;\n", d, d, s);
        return 0;
    case 4: /* XOR_R */
        sb_printf(e, "    xor.b64 %s, %s, %s;\n", d, d, s);
        return 0;
    case 5: /* ADD_RS */
        sh = imm32 & 63u;
        if (sh == 0u) {
            sb_printf(e, "    add.u64 %s, %s, %s;\n", d, d, s);
        } else {
            sb_printf(e, "    shl.b64 %%ta, %s, %u;\n", s, sh);
            sb_printf(e, "    add.u64 %s, %s, %%ta;\n", d, d);
        }
        return 0;
    case 6: /* ROR_C */
        sh = imm32 & 63u;
        if (sh != 0u) {
            sb_printf(e, "    shr.u64 %%ta, %s, %u;\n", d, sh);
            sb_printf(e, "    shl.b64 %%tb, %s, %u;\n", d, 64u - sh);
            sb_printf(e, "    or.b64 %s, %%ta, %%tb;\n", d);
        }
        return 0;
    case 7: /* ADD_C */
        sb_printf(e, "    add.u64 %s, %s, 0x%016llx;\n", d, d,
                  (unsigned long long)sext64(imm32));
        return 0;
    case 8: /* XOR_C */
        sb_printf(e, "    xor.b64 %s, %s, 0x%016llx;\n", d, d,
                  (unsigned long long)sext64(imm32));
        return 0;
    default:
        return -1;
    }
}

char *equix_hashx_ptx_generate(const uint64_t keys[4],
                               const uint64_t prog[512],
                               size_t *out_len)
{
    sb e;
    uint32_t i;
    uint32_t target_idx = 0;
    int j;
    int seen_target = 0;

    if (keys == NULL || prog == NULL) {
        return NULL;
    }
    (void)keys; /* keys are kernel parameters; the program is baked in */
    memset(&e, 0, sizeof(e));

    sb_puts(&e, "/*\n");
    sb_puts(&e, " * equix-hashx-jit.ptx -- program-specialized HashX (C-emitted).\n");
    sb_puts(&e, " * Generated by src/hashx_jit.c; do not edit by hand.\n");
    sb_puts(&e, " *\n");
    sb_puts(&e, " * equix_hashx_jit(k0..k3, out_ptr, start, count):\n");
    sb_puts(&e, " *   thread i computes H(start+i) and stores it at out_ptr[i].\n");
    sb_puts(&e, " */\n\n");
    sb_puts(&e, ".version 7.5\n");
    sb_puts(&e, ".target sm_75\n");
    sb_puts(&e, ".address_size 64\n\n");
    sb_puts(&e, ".visible .entry equix_hashx_jit(\n");
    sb_puts(&e, "    .param .u64 k0, .param .u64 k1, .param .u64 k2, .param .u64 k3,\n");
    sb_puts(&e, "    .param .u64 out_ptr,\n");
    sb_puts(&e, "    .param .u32 start,\n");
    sb_puts(&e, "    .param .u32 count\n");
    sb_puts(&e, ") {\n");
    sb_puts(&e, "    .reg .pred %p, %pbe;\n");
    sb_puts(&e, "    .reg .u32 %nt, %ct, %tx, %idx, %pos, %start, %count, %res, %zero, %t0;\n");
    sb_puts(&e, "    .reg .u64 %k0, %k1, %k2, %k3, %out, %nonce, %off, %ad, %hash;\n");
    sb_puts(&e, "    .reg .u64 %v0, %v1, %v2, %v3, %ta, %tb;\n");
    sb_puts(&e, "    .reg .u64 %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7;\n\n");

    for (i = 0; i < 4u; i++) {
        sb_printf(&e, "    ld.param.u64 %%k%u, [k%u];\n", i, i);
    }
    sb_puts(&e, "    ld.param.u64 %out, [out_ptr];\n");
    sb_puts(&e, "    ld.param.u32 %start, [start];\n");
    sb_puts(&e, "    ld.param.u32 %count, [count];\n\n");
    sb_puts(&e, "    mov.u32 %nt, %ntid.x;\n");
    sb_puts(&e, "    mov.u32 %ct, %ctaid.x;\n");
    sb_puts(&e, "    mov.u32 %tx, %tid.x;\n");
    sb_puts(&e, "    mad.lo.u32 %idx, %ct, %nt, %tx;\n");
    sb_puts(&e, "    setp.ge.u32 %p, %idx, %count;\n");
    sb_puts(&e, "    @%p bra BB_DONE;\n");
    sb_puts(&e, "    mov.u32 %pos, %idx;\n");
    sb_puts(&e, "    add.u32 %idx, %idx, %start;\n");
    sb_puts(&e, "    cvt.u64.u32 %nonce, %idx;\n\n");

    sb_puts(&e, "    /* ---- HashX register expansion: SipHash-2-4 ctr, 512-bit ---- */\n");
    sb_puts(&e, "    mov.u64 %v0, %k0;\n");
    sb_puts(&e, "    mov.u64 %v1, %k1;\n");
    sb_puts(&e, "    mov.u64 %v2, %k2;\n");
    sb_puts(&e, "    mov.u64 %v3, %k3;\n");
    sb_puts(&e, "    xor.b64 %v1, %v1, 0xee;\n");
    sb_puts(&e, "    xor.b64 %v3, %v3, %nonce;\n");
    sipround(&e);
    sipround(&e);
    sb_puts(&e, "    xor.b64 %v0, %v0, %nonce;\n");
    sb_puts(&e, "    xor.b64 %v2, %v2, 0xee;\n");
    for (j = 0; j < 4; j++) {
        sipround(&e);
    }
    for (i = 0; i < 4u; i++) {
        sb_printf(&e, "    mov.u64 %%r%u, %%v%u;\n", i, i);
    }
    sb_puts(&e, "    xor.b64 %v1, %v1, 0xdd;\n");
    for (j = 0; j < 4; j++) {
        sipround(&e);
    }
    for (i = 0; i < 4u; i++) {
        sb_printf(&e, "    mov.u64 %%r%u, %%v%u;\n", 4u + i, i);
    }
    sb_puts(&e, "\n    mov.u32 %zero, 0;\n");
    sb_puts(&e, "    setp.eq.u32 %pbe, %zero, %zero;\n");
    sb_puts(&e, "    mov.u32 %res, 0;\n\n");

    /* Program, unrolled.  A taken branch is a back-edge to the TARGET label;
     * the branch-enable predicate is cleared before the jump so the second
     * pass falls through. */
    for (i = 0; i < 512u; i++) {
        uint64_t ins = prog[i];
        uint32_t op = (uint32_t)(ins & 0xffULL);
        uint32_t dst = (uint32_t)((ins >> 8) & 7ULL);
        uint32_t src = (uint32_t)((ins >> 11) & 7ULL);
        uint32_t imm = (uint32_t)(ins >> 14);

        if (op == 9u) { /* TARGET */
            target_idx = i;
            seen_target = 1;
            sb_printf(&e, "BB_TGT_%u:\n", i);
            continue;
        }
        if (op == 10u) { /* BRANCH */
            if (!seen_target) {
                free(e.p);
                return NULL;
            }
            sb_printf(&e, "    /* %u: BRANCH -> %u */\n", i, target_idx);
            sb_printf(&e, "    and.b32 %%t0, %%res, 0x%08x;\n", imm);
            sb_puts(&e, "    setp.eq.u32 %p, %t0, 0;\n");
            sb_puts(&e, "    and.pred %p, %p, %pbe;\n");
            sb_puts(&e, "    @%p xor.pred %pbe, %pbe, %pbe;\n");
            sb_printf(&e, "    @%%p bra BB_TGT_%u;\n", target_idx);
            continue;
        }
        if (emit_op(&e, op, dst, src, imm) != 0) {
            free(e.p);
            return NULL;
        }
    }

    sb_puts(&e, "\n    /* ---- finalisation: feed-forward, two SipRounds, xor halves ---- */\n");
    sb_puts(&e, "    add.u64 %r0, %r0, %k0;\n");
    sb_puts(&e, "    add.u64 %r1, %r1, %k1;\n");
    sb_puts(&e, "    add.u64 %r6, %r6, %k2;\n");
    sb_puts(&e, "    add.u64 %r7, %r7, %k3;\n");
    for (j = 0; j < 2; j++) {
        uint32_t base = (uint32_t)(j * 4);
        for (i = 0; i < 4u; i++) {
            sb_printf(&e, "    mov.u64 %%v%u, %%r%u;\n", i, base + i);
        }
        sipround(&e);
        for (i = 0; i < 4u; i++) {
            sb_printf(&e, "    mov.u64 %%r%u, %%v%u;\n", base + i, i);
        }
    }
    sb_puts(&e, "    xor.b64 %hash, %r0, %r4;\n\n");
    sb_puts(&e, "    mul.wide.u32 %off, %pos, 8;\n");
    sb_puts(&e, "    add.u64 %ad, %out, %off;\n");
    sb_puts(&e, "    st.global.u64 [%ad], %hash;\n");
    sb_puts(&e, "\nBB_DONE:\n");
    sb_puts(&e, "    ret;\n");
    sb_puts(&e, "}\n");

    if (e.oom) {
        free(e.p);
        return NULL;
    }
    if (out_len != NULL) {
        *out_len = e.len;
    }
    return e.p;
}

void equix_hashx_ptx_free(char *ptx)
{
    free(ptx);
}
