/*
 * sass_jit.c -- direct SM75 SASS emitter for the program-specialized HashX
 * kernel.
 *
 * The emitter writes 128-bit SASS instructions straight into a local buffer
 * and wraps them in a minimal CUDA ELF cubin.  The CUDA driver only has to
 * load the cubin; ptxas / PTX JIT never runs at solve time.
 *
 * Encoding notes (Turing SM75, verified against nvdisasm):
 *   bits   0..11  opcode / operand form
 *   bits  12..15  guard predicate (12..14 index, 15 negate)
 *   bits  16..23  destination register
 *   bits  24..31  first source register (Ra)
 *   bits  32..39  second source register (Rb)
 *   bits  64..71  third source register (Rc)
 *   bits 105..108 stall, 109 yield, 110..112 write barrier,
 *   bits 113..115 read barrier, 116..121 wait mask, 122..125 reuse.
 *
 * This file intentionally uses a small, regular subset of SASS: MOV, IMAD,
 * IMAD.WIDE.U32, IADD3, IADD3.X, LOP3.LUT, SHF, ISETP, SEL-free predicate
 * logic (PLOP3), S2R, STG, BRA, BSSY/BSYNC, EXIT, NOP.
 *
 * The scheduler latency model, WAW rules, IADD3.X carry-predicate encoding,
 * diagnostic environment overrides and validation procedure are documented in
 * docs/SASS_SCHEDULER.md.
 */

#include "sass_jit.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define RZ 255u
#define PT 7u

/* Fixed register assignment used by the synthesized kernel. */
enum {
    R_ONE = 0,
    R_EIGHT = 1,
    R_RES = 2,
    R_SCRATCH = 3,
    R_OUT_LO = 4,
    R_OUT_HI = 5,
    R_K0_LO = 6,
    R_K0_HI = 7,
    R_K1_LO = 8,
    R_K1_HI = 9,
    R_K2_LO = 10,
    R_K2_HI = 11,
    R_K3_LO = 12,
    R_K3_HI = 13,
    R_POS = 14,
    R_NONCE = 15,
    R_V0_LO = 16,
    R_V0_HI = 17,
    R_V1_LO = 18,
    R_V1_HI = 19,
    R_V2_LO = 20,
    R_V2_HI = 21,
    R_V3_LO = 22,
    R_V3_HI = 23,
    R_R0_LO = 24,
    R_R0_HI = 25,
    R_R1_LO = 26,
    R_R1_HI = 27,
    R_R2_LO = 28,
    R_R2_HI = 29,
    R_R3_LO = 30,
    R_R3_HI = 31,
    R_R4_LO = 32,
    R_R4_HI = 33,
    R_R5_LO = 34,
    R_R5_HI = 35,
    R_R6_LO = 36,
    R_R6_HI = 37,
    R_R7_LO = 38,
    R_R7_HI = 39,
    R_TMP_BASE = 40
};

/* Compact temp map.  R3-R13 and R15 are free once the prologue has run;
 * R16-R23 (the SipHash v registers) are dead during the 512 HashX ops, so
 * the high temps can live there.  This keeps the high-water register at
 * R39.
 *
 * SM75 kernels need two declared registers of headroom above the highest
 * register actually referenced: every ptxas-generated SM75 cubin declares
 * REGCOUNT = max_used_register + 3.  If the code touches REGCOUNT-2 or
 * REGCOUNT-1 the GPU raises CUDA_ERROR_ILLEGAL_INSTRUCTION at that first
 * instruction.  With max_used = R39, declare at least 42; 48 also keeps
 * the kernel in the same 64K-register occupancy bucket for 256-thread
 * blocks on Turing.
 *
 * IMPORTANT: pairs used as 64-bit operands must start on an even register.
 * TMP0:TMP1, TMP2:TMP3, TMP4:TMP5, TMP6:TMP7 and TMP17:TMP18 are all used
 * as register pairs (IMAD.WIDE/STG.E.64), so each pair below starts even.
 * TMP0..TMP2 are also used during SipHash init/finalization while R16-R23
 * are live, so those three stay in the non-v range. */
static const uint8_t tmp_reg_map[19] = {
    4, 5,          /* TMP0:TMP1  = R4:R5 */
    6, 7,          /* TMP2:TMP3  = R6:R7 */
    8, 9,          /* TMP4:TMP5  = R8:R9 */
    10, 11,        /* TMP6:TMP7  = R10:R11 */
    3, 15, 16,     /* TMP8=R3, TMP9=R15, TMP10=R16 (singles) */
    17, 18, 19, 20, 21, 22, /* TMP11..TMP16 (currently unused) */
    12, 13         /* TMP17:TMP18 = R12:R13 (SMULH result pair) */
};
#define TMP(n) (tmp_reg_map[(n)])

#define NUM_REGS 48u

/*
 * Diagnostic feature gates.  EQUIX_SASS_DISABLE is a bitmask; when a bit is
 * set, that optimization is replaced by the pre-optimization instruction
 * sequence.  Default 0 keeps the optimized emitter unchanged.
 */
#define SD_NOSCHED        0x001u /* keep conservative stall=11 control words */
#define SD_OLD_BRANCH     0x002u /* MOV_I+LOP3+ISETP branch condition */
#define SD_OLD_ROT        0x004u /* no in-place/PRMT rotate fast paths */
#define SD_OLD_MUL        0x008u /* old SUB/SMULH/MUL64/UMULH sequences */
#define SD_OLD_XORCONST   0x010u /* old ADD_C/XOR_C immediate sequences */
#define SD_OLD_PROLOGUE   0x020u /* old index/count/start instruction forms */
#define SD_OLD_KEYADD     0x040u /* old final key-add sequences */
#define SD_OLD_ADDR       0x080u /* old final output-address form */
#define SD_OLD_SIPCONST   0x100u /* old SipHash constant XOR sequences */
#define SD_NO_BSSY       0x200u /* omit BSSY/BSYNC/BMOV around branch loops */
#define SD_EARLY_SENTINEL 0x400u /* store sentinel before HashX to trace stores */

static unsigned g_sass_disable;

static unsigned sass_disable_from_env(void)
{
    const char *v = getenv("EQUIX_SASS_DISABLE");
    if (v == NULL || *v == '\0') {
        return 0u;
    }
    return (unsigned)strtoul(v, NULL, 0);
}

/* Predicates. */
enum { P_CARRY = 0, P_CARRY2 = 1, P_CARRY3 = 2, P_CARRY4 = 3,
       P_SIGNA = 4, P_SIGNB = 5, P_PBE = 6 };

/* SHF modifier bits (high word).  Vowel: U64 is 0x200, U32 is 0x600,
 * .R is 0x1000, .HI is 0x10000. */
enum {
    SHF_L_U32 = 0x0600,
    SHF_L_U64_HI = 0x10200,
    SHF_R_U64 = 0x1200,
    SHF_R_U32_HI = 0x11600
};

/* ISETP low-16-bit variant patterns (high word). */
enum {
    ISETP_NE_U32 = 0x5070,
    ISETP_EQ_U32 = 0x2070,
    ISETP_GE_U32 = 0x6070,
    ISETP_LT_S32 = 0x1270
};

typedef struct {
    uint64_t *code; /* pairs of (low, high) */
    size_t n;
    size_t cap;
    int oom;
} sass_buf;

static uint64_t field(uint64_t w, unsigned pos, unsigned width, uint64_t value)
{
    uint64_t mask = (width >= 64u) ? ~0ULL : ((1ULL << width) - 1ULL);
    return (w & ~(mask << pos)) | ((value & mask) << pos);
}

static int reserve(sass_buf *s, size_t count)
{
    size_t cap;
    uint64_t *p;
    if (s->oom) {
        return 0;
    }
    if (s->n + count <= s->cap) {
        return 1;
    }
    cap = s->cap ? s->cap : 4096u;
    while (cap < s->n + count) {
        cap *= 2u;
    }
    p = (uint64_t *)realloc(s->code, cap * 2u * sizeof(uint64_t));
    if (p == NULL) {
        s->oom = 1;
        return 0;
    }
    s->code = p;
    s->cap = cap;
    return 1;
}

static void append(sass_buf *s, uint64_t low, uint64_t high)
{
    if (!reserve(s, 1)) {
        return;
    }
    s->code[2u * s->n] = low;
    s->code[2u * s->n + 1u] = high;
    s->n++;
}

/*
 * Emit one instruction and install a conservative control word.
 * stall=11, yield=1, read barrier=none.  write barrier is 7 (none) except
 * for S2R, and wait is 0 except for the first S2R consumer.
 */
static void emit_ctrl(sass_buf *s, uint64_t low, uint64_t high,
                      unsigned guard, unsigned wait, unsigned wscore)
{
    unsigned ctrl;
    low = field(low, 12, 4, guard);
    high &= ~(0x1fffffULL << 41);
    ctrl = 11u | (1u << 4) | ((wscore & 7u) << 5) | (7u << 8) |
           ((wait & 0x3fu) << 11);
    high |= (uint64_t)ctrl << 41;
    append(s, low, high);
}

static void emit(sass_buf *s, uint64_t low, uint64_t high, unsigned guard)
{
    emit_ctrl(s, low, high, guard, 0, 7);
}

/* ------------------------------------------------------------------ */
/* Instruction emitters                                               */
/* ------------------------------------------------------------------ */

static void mov_r(sass_buf *s, unsigned rd, unsigned ra, unsigned guard)
{
    uint64_t low = 0x0000000000017202ULL; /* MOV R1,R2 form */
    uint64_t high = 0x0000000000000f00ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 32, 8, ra);
    emit(s, low, high, guard);
}

static void mov_i(sass_buf *s, unsigned rd, uint32_t imm, unsigned guard)
{
    uint64_t low = 0x0000000000007802ULL;
    uint64_t high = 0x0000000000000f00ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 32, 32, imm);
    emit(s, low, high, guard);
}

static void mov_c(sass_buf *s, unsigned rd, uint32_t byte_off, unsigned guard)
{
    uint64_t low = 0x0000000000007a02ULL;
    uint64_t high = 0x0000000000000f00ULL; /* c[0x0] */
    low = field(low, 16, 8, rd);
    low = field(low, 40, 8, (byte_off >> 2) & 0xffu);
    emit(s, low, high, guard);
}

static void imad(sass_buf *s, unsigned rd, unsigned ra, unsigned rb,
                 unsigned rc, unsigned guard, unsigned wait)
{
    uint64_t low = 0x0000000000007224ULL;
    uint64_t high = 0x00000000078e0000ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 32, 8, rb);
    high = field(high, 0, 8, rc);
    emit_ctrl(s, low, high, guard, wait, 7);
}

static void imad_c(sass_buf *s, unsigned rd, unsigned ra, uint32_t byte_off,
                   unsigned rc, unsigned guard, unsigned wait)
{
    uint64_t low = 0x0000000000007a24ULL;
    uint64_t high = 0x00000000078e0000ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 40, 8, (byte_off >> 2) & 0xffu);
    high = field(high, 0, 8, rc);
    emit_ctrl(s, low, high, guard, wait, 7);
}

static void imad_wide(sass_buf *s, unsigned rd, unsigned ra, unsigned rb,
                      unsigned rc, unsigned guard)
{
    uint64_t low = 0x0000000000007225ULL;
    uint64_t high = 0x00000000078e0000ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 32, 8, rb);
    high = field(high, 0, 8, rc);
    emit(s, low, high, guard);
}

static void imad_wide_c(sass_buf *s, unsigned rd, unsigned ra, unsigned rb,
                        uint32_t byte_off, unsigned guard)
{
    uint64_t low = 0x0000000000007625ULL;
    uint64_t high = 0x00000000078e0000ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 40, 8, (byte_off >> 2) & 0xffu);
    high = field(high, 0, 8, rb);
    emit(s, low, high, guard);
}

static void iadd3(sass_buf *s, unsigned rd, unsigned ra, unsigned rb,
                  unsigned rc, unsigned cout, unsigned guard)
{
    uint64_t low = 0x0000000000007210ULL;
    uint64_t high = 0x0000000007f1e000ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 32, 8, rb);
    high = field(high, 0, 8, rc);
    high = field(high, 81 - 64, 3, cout);
    emit(s, low, high, guard);
}

static void iadd3x(sass_buf *s, unsigned rd, unsigned ra, unsigned rb,
                   unsigned rc, unsigned cin, unsigned cout, unsigned guard)
{
    uint64_t low = 0x0000000000007210ULL;
    uint64_t high = 0x00000000007e0400ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 32, 8, rb);
    high = field(high, 0, 8, rc);
    high = field(high, 87 - 64, 3, cin);
    high = field(high, 81 - 64, 3, cout); /* Pu: carry-out */
    /* Pq is a second carry-in; our arithmetic never needs it, so pass
     * !PT (false) by setting bit 80, the Pq negation bit. */
    high = field(high, 77 - 64, 3, PT);
    high = field(high, 16, 1, 1);
    emit(s, low, high, guard);
}

static void iadd3_neg_b(sass_buf *s, unsigned rd, unsigned ra, unsigned rb,
                        unsigned rc, unsigned cout, unsigned guard)
{
    uint64_t low = 0x0000000000007210ULL;
    uint64_t high = 0x0000000007f1e000ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 32, 8, rb);
    low = field(low, 63, 1, 1); /* -Rb */
    high = field(high, 0, 8, rc);
    high = field(high, 81 - 64, 3, cout);
    emit(s, low, high, guard);
}

static void iadd3x_inv_b(sass_buf *s, unsigned rd, unsigned ra, unsigned rb,
                         unsigned rc, unsigned cin, unsigned cout,
                         unsigned guard)
{
    uint64_t low = 0x0000000000007210ULL;
    uint64_t high = 0x00000000007e0400ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 32, 8, rb);
    low = field(low, 63, 1, 1); /* ~Rb */
    high = field(high, 0, 8, rc);
    high = field(high, 87 - 64, 3, cin);
    high = field(high, 81 - 64, 3, cout);
    high = field(high, 77 - 64, 3, PT);
    high = field(high, 16, 1, 1);
    emit(s, low, high, guard);
}

static void iadd3_c(sass_buf *s, unsigned rd, unsigned ra, uint32_t byte_off,
                    unsigned rc, unsigned cout, unsigned guard)
{
    uint64_t low = 0x0000000000007a10ULL;
    uint64_t high = 0x0000000007f1e000ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 40, 8, (byte_off >> 2) & 0xffu);
    high = field(high, 0, 8, rc);
    high = field(high, 81 - 64, 3, cout);
    emit(s, low, high, guard);
}

static void iadd3x_c(sass_buf *s, unsigned rd, unsigned ra, uint32_t byte_off,
                     unsigned rc, unsigned cin, unsigned cout, unsigned guard)
{
    uint64_t low = 0x0000000000007a10ULL;
    uint64_t high = 0x00000000007e0400ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 40, 8, (byte_off >> 2) & 0xffu);
    high = field(high, 0, 8, rc);
    high = field(high, 87 - 64, 3, cin);
    high = field(high, 81 - 64, 3, cout);
    high = field(high, 77 - 64, 3, PT);
    high = field(high, 16, 1, 1);
    emit(s, low, high, guard);
}

static void iadd3_imm(sass_buf *s, unsigned rd, unsigned ra, uint32_t imm,
                      unsigned rc, unsigned cout, unsigned guard)
{
    uint64_t low = 0x0000000000007810ULL;
    uint64_t high = 0x0000000007f1e000ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 32, 32, imm);
    high = field(high, 0, 8, rc);
    high = field(high, 81 - 64, 3, cout);
    emit(s, low, high, guard);
}

static void iadd3x_imm(sass_buf *s, unsigned rd, unsigned ra, uint32_t imm,
                       unsigned rc, unsigned cin, unsigned cout, unsigned guard)
{
    uint64_t low = 0x0000000000007810ULL;
    uint64_t high = 0x00000000007e0400ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 32, 32, imm);
    high = field(high, 0, 8, rc);
    high = field(high, 87 - 64, 3, cin);
    high = field(high, 81 - 64, 3, cout);
    high = field(high, 77 - 64, 3, PT);
    high = field(high, 16, 1, 1);
    emit(s, low, high, guard);
}

static void lop3(sass_buf *s, unsigned rd, unsigned ra, unsigned rb,
                 unsigned rc, unsigned lut, unsigned guard)
{
    uint64_t low = 0x0000000000007212ULL;
    uint64_t high = 0x00000000078e0000ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 32, 8, rb);
    high = field(high, 0, 8, rc);
    high = field(high, 8, 8, lut); /* bits 72..79 */
    emit(s, low, high, guard);
}

static void lop3_imm(sass_buf *s, unsigned rd, unsigned ra, uint32_t imm,
                     unsigned rc, unsigned lut, unsigned guard)
{
    uint64_t low = 0x0000000000007812ULL;
    uint64_t high = 0x00000000078e0000ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 32, 32, imm);
    high = field(high, 0, 8, rc);
    high = field(high, 8, 8, lut);
    emit(s, low, high, guard);
}

static void lop3_imm_pred(sass_buf *s, unsigned pdest, unsigned rd,
                          unsigned ra, uint32_t imm, unsigned rc,
                          unsigned lut, unsigned guard)
{
    uint64_t low = 0x0000000000007812ULL;
    uint64_t high = 0x00000000078e0000ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 32, 32, imm);
    high = field(high, 0, 8, rc);
    high = field(high, 8, 8, lut);
    high = field(high, 81 - 64, 3, pdest);
    emit(s, low, high, guard);
}

static void shf(sass_buf *s, unsigned rd, unsigned ra, unsigned shift,
                unsigned rc, unsigned variant, unsigned guard)
{
    uint64_t low = 0x0000000000007819ULL;
    uint64_t high = variant;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 32, 6, shift);
    high = field(high, 0, 8, rc);
    emit(s, low, high, guard);
}

static void prmt(sass_buf *s, unsigned rd, unsigned ra, uint16_t selector,
                 unsigned rb, unsigned guard)
{
    uint64_t low = 0x0000000000007816ULL;
    uint64_t high = 0x0000000000000000ULL;
    low = field(low, 16, 8, rd);
    low = field(low, 24, 8, ra);
    low = field(low, 32, 16, selector);
    high = field(high, 0, 8, rb);
    emit(s, low, high, guard);
}

static void isetp(sass_buf *s, unsigned variant, unsigned ra, unsigned rb,
                  unsigned pout, unsigned pout2, unsigned pin, unsigned guard)
{
    uint64_t low = 0x000000000000720cULL;
    uint64_t high = variant;
    low = field(low, 24, 8, ra);
    low = field(low, 32, 8, rb);
    high = field(high, 81 - 64, 3, pout);
    high = field(high, 84 - 64, 3, pout2);
    high = field(high, 87 - 64, 3, pin);
    emit(s, low, high, guard);
}

static void isetp_c(sass_buf *s, unsigned variant, unsigned ra, uint32_t byte_off,
                    unsigned pout, unsigned pout2, unsigned pin, unsigned guard)
{
    uint64_t low = 0x0000000000007a0cULL;
    uint64_t high = variant;
    low = field(low, 24, 8, ra);
    low = field(low, 40, 8, (byte_off >> 2) & 0xffu);
    high = field(high, 81 - 64, 3, pout);
    high = field(high, 84 - 64, 3, pout2);
    high = field(high, 87 - 64, 3, pin);
    emit(s, low, high, guard);
}

static void s2r(sass_buf *s, unsigned rd, unsigned sr)
{
    uint64_t low = 0x0000000000007919ULL;
    uint64_t high = 0x0000000000000000ULL;
    low = field(low, 16, 8, rd);
    high = field(high, 8, 8, sr);
    emit_ctrl(s, low, high, PT, 0, 0); /* writes scoreboard 0 */
}

static void stg64(sass_buf *s, unsigned addr, unsigned data, unsigned guard)
{
    uint64_t low = 0x0000000000007386ULL;
    uint64_t high = 0x000000000010eb00ULL; /* .E.64.SYS */
    low = field(low, 24, 8, addr);
    low = field(low, 32, 8, data);
    emit(s, low, high, guard);
}

static void exit_(sass_buf *s, unsigned guard)
{
    emit(s, 0x000000000000094dULL, 0x0000000003800000ULL, guard);
}

static void bmov_clear(sass_buf *s)
{
    emit(s, 0x0000000000ff7355ULL, 0x0000000000100000ULL, PT);
}

static void bssy(sass_buf *s, uint32_t off)
{
    uint64_t low = 0x0000000000007945ULL;
    uint64_t high = 0x0000000003800000ULL;
    low = field(low, 32, 32, off);
    emit(s, low, high, PT);
}

static void bsync(sass_buf *s)
{
    emit(s, 0x0000000000007941ULL, 0x0000000003800000ULL, PT);
}

static void bra(sass_buf *s, int32_t off, unsigned guard)
{
    uint64_t low = 0x0000000000001947ULL;
    uint64_t high = 0x000000000383ffffULL;
    low = field(low, 32, 32, (uint32_t)off);
    emit(s, low, high, guard);
}

/* PLOP3: dest = ~A & B, with C=PT and LUT=0x8. */
static void plop3_not_and(sass_buf *s, unsigned dest, unsigned a, unsigned b)
{
    uint64_t low = 0x000000000000781cULL;
    uint64_t high = 0x0000000003f00170ULL;
    high = field(high, 81 - 64, 3, dest);
    high = field(high, 87 - 64, 3, a);
    high = field(high, 77 - 64, 3, b);
    emit(s, low, high, PT);
}

/* PLOP3 init: dest = true (LUT 0x80, all inputs PT). */
static void plop3_true(sass_buf *s, unsigned dest)
{
    uint64_t low = 0x000000000000781cULL;
    uint64_t high = 0x0000000003f0f070ULL;
    high = field(high, 81 - 64, 3, dest);
    emit(s, low, high, PT);
}

static void nop(sass_buf *s)
{
    append(s, 0x0000000000007918ULL, 0x000fc00000000000ULL);
}

/* ------------------------------------------------------------------ */
/* Dependency-aware control-word scheduler                            */
/* ------------------------------------------------------------------ */
/*
 * ptxas does not put stall=11 on every instruction.  It uses back-to-back
 * issue for independent instructions and waits only where a consumer needs a
 * producer's result.  We keep the emitted instruction order fixed and only
 * rewrite the stall/yield bits in the 128-bit control word.
 *
 * The fixed-latency model is deliberately conservative:
 *   - normal ALU / immediate move result: 6 cycles
 *   - register-to-register MOV result: 10 cycles
 *   - IMAD.WIDE result:         8 cycles
 *   - predicate result:         4 cycles for ALU/predicate consumers,
 *                              12 cycles before an ALU guard,
 *                              14 cycles before a branch/exit guard
 *
 * S2R is variable-latency and already uses write scoreboard 0 with a wait
 * mask on its consumer.  We do not add a fixed wait for its register result.
 */

#define LAT_ALU   6u
#define LAT_WIDE  8u
#define LAT_PRED  4u
#define LAT_BRANCH 14u
#define LAT_GUARD 12u
#define LAT_MOV_REG 10u

/* Optional runtime overrides for diagnosing hardware latency assumptions. */
static unsigned g_lat_alu = LAT_ALU;
static unsigned g_lat_wide = LAT_WIDE;
static unsigned g_lat_pred = LAT_PRED;
static unsigned g_lat_branch = LAT_BRANCH;
static unsigned g_lat_guard = LAT_GUARD;
static unsigned g_lat_mov_reg = LAT_MOV_REG;
static unsigned g_s2r_gap = 1u;
static unsigned g_min_stall = 1u;
static unsigned g_ctrl_gap = 0u;
static unsigned g_normal_gap = 0u;
static unsigned g_waw = 0u;
static unsigned g_mul_disable = 0u;
static unsigned g_op_lat[4096];

static unsigned sass_env_lat(const char *name, unsigned def)
{
    const char *v = getenv(name);
    unsigned long val;
    if (v == NULL || *v == '\0') {
        return def;
    }
    val = strtoul(v, NULL, 0);
    if (val < 1u || val > 30u) {
        return def;
    }
    return (unsigned)val;
}

static void sass_load_schedule_params(void)
{
    g_lat_alu = sass_env_lat("EQUIX_SASS_ALU_LAT", LAT_ALU);
    g_lat_wide = sass_env_lat("EQUIX_SASS_WIDE_LAT", LAT_WIDE);
    g_lat_pred = sass_env_lat("EQUIX_SASS_PRED_LAT", LAT_PRED);
    g_lat_branch = sass_env_lat("EQUIX_SASS_BRANCH_LAT", LAT_BRANCH);
    g_lat_guard = sass_env_lat("EQUIX_SASS_GUARD_LAT", LAT_GUARD);
    g_lat_mov_reg = sass_env_lat("EQUIX_SASS_MOVREG_LAT", LAT_MOV_REG);
    g_s2r_gap = sass_env_lat("EQUIX_SASS_S2R_GAP", 1u);
    g_min_stall = sass_env_lat("EQUIX_SASS_MIN_STALL", 1u);
    {
        const char *v = getenv("EQUIX_SASS_CTRL_GAP");
        unsigned long val = (v != NULL && *v != '\0') ? strtoul(v, NULL, 0) : 0u;
        g_ctrl_gap = (val <= 30u) ? (unsigned)val : 0u;
    }
    {
        const char *v = getenv("EQUIX_SASS_NORMAL_GAP");
        unsigned long val = (v != NULL && *v != '\0') ? strtoul(v, NULL, 0) : 0u;
        g_normal_gap = (val <= 30u) ? (unsigned)val : 0u;
    }
    {
        const char *v = getenv("EQUIX_SASS_WAW");
        g_waw = (v == NULL || *v == '\0' || strtoul(v, NULL, 0) != 0u) ? 1u : 0u;
    }
    {
        const char *v = getenv("EQUIX_SASS_MUL_DISABLE");
        g_mul_disable = (v != NULL && *v != '\0') ? (unsigned)strtoul(v, NULL, 0) : 0u;
    }
    memset(g_op_lat, 0, sizeof(g_op_lat));
    {
        const char *v = getenv("EQUIX_SASS_OP_LAT");
        while (v != NULL && *v != '\0') {
            char *end = NULL;
            unsigned long op = strtoul(v, &end, 0);
            unsigned long lat;
            if (end == NULL || *end != ':') {
                break;
            }
            v = end + 1;
            lat = strtoul(v, &end, 0);
            if (op < 4096u && lat >= 1u && lat <= 30u) {
                g_op_lat[op] = (unsigned)lat;
            }
            v = end;
            if (v != NULL && *v == ',') {
                v++;
            } else {
                break;
            }
        }
    }
}

typedef struct {
    uint8_t src_reg[8];    unsigned n_src_reg;
    uint8_t src_p_alu[8];  unsigned n_src_p_alu;
    uint8_t src_p_br[4];   unsigned n_src_p_br;
    uint8_t src_p_guard[4]; unsigned n_src_p_guard;
    uint8_t dst_reg[4];    unsigned n_dst_reg;
    uint8_t dst_pred[4];   unsigned n_dst_pred;
    uint8_t reg_lat;
    uint8_t min_gap;
    uint8_t known;
} dep_info;

static void d_add_reg(dep_info *d, uint8_t *arr, unsigned *n, unsigned r)
{
    if (r == RZ || *n >= 8u) {
        return;
    }
    arr[(*n)++] = (uint8_t)r;
}

static void d_add_pair(dep_info *d, uint8_t *arr, unsigned *n, unsigned r)
{
    if (r == RZ) {
        return;
    }
    d_add_reg(d, arr, n, r);
    d_add_reg(d, arr, n, (r + 1u) & 0xffu);
}

static void d_add_pred(uint8_t *arr, unsigned *n, unsigned p)
{
    if (p == PT || *n >= 8u) {
        return;
    }
    arr[(*n)++] = (uint8_t)p;
}

static void d_add_pred4(uint8_t *arr, unsigned *n, unsigned p)
{
    if (p == PT || *n >= 4u) {
        return;
    }
    arr[(*n)++] = (uint8_t)p;
}

static void d_add_dst_reg(dep_info *d, unsigned r)
{
    if (r == RZ || d->n_dst_reg >= 4u) {
        return;
    }
    d->dst_reg[d->n_dst_reg++] = (uint8_t)r;
}

static void d_add_dst_pair(dep_info *d, unsigned r)
{
    if (r == RZ) {
        return;
    }
    d_add_dst_reg(d, r);
    d_add_dst_reg(d, (r + 1u) & 0xffu);
}

static void d_add_dst_pred(dep_info *d, unsigned p)
{
    if (p == PT || d->n_dst_pred >= 4u) {
        return;
    }
    d->dst_pred[d->n_dst_pred++] = (uint8_t)p;
}

static void decode_dep(uint64_t low, uint64_t high, dep_info *d)
{
    unsigned op;
    unsigned guard;
    int branch_guard = 0;

    memset(d, 0, sizeof(*d));
    d->reg_lat = (uint8_t)g_lat_alu;
    d->min_gap = 1u;

    op = (unsigned)(low & 0xfffu);
    guard = (unsigned)((low >> 12) & 0xfu);

    switch (op) {
    case 0x202u: /* MOV reg */
        d_add_dst_reg(d, (unsigned)((low >> 16) & 0xffu));
        d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((low >> 32) & 0xffu));
        d->reg_lat = (uint8_t)g_lat_mov_reg;
        d->known = 1u;
        break;
    case 0x802u: /* MOV imm */
    case 0xa02u: /* MOV constant */
        d_add_dst_reg(d, (unsigned)((low >> 16) & 0xffu));
        d->known = 1u;
        break;
    case 0x224u: /* IMAD */
    case 0xa24u: /* IMAD, constant-bank B */
        d_add_dst_reg(d, (unsigned)((low >> 16) & 0xffu));
        d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((low >> 24) & 0xffu));
        if (op == 0x224u) {
            d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((low >> 32) & 0xffu));
        }
        d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((high >> 0) & 0xffu));
        d->known = 1u;
        break;
    case 0x225u: /* IMAD.WIDE, register C */
    case 0x625u: /* IMAD.WIDE, constant-bank C */
        d_add_dst_pair(d, (unsigned)((low >> 16) & 0xffu));
        d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((low >> 24) & 0xffu));
        if (op == 0x225u) {
            d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((low >> 32) & 0xffu));
            d_add_pair(d, d->src_reg, &d->n_src_reg, (unsigned)((high >> 0) & 0xffu));
        } else {
            d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((high >> 0) & 0xffu));
        }
        d->reg_lat = (uint8_t)g_lat_wide;
        d->known = 1u;
        break;
    case 0x210u: /* IADD3 / IADD3.X, register B */
    case 0xa10u: /* IADD3 / IADD3.X, constant B */
    case 0x810u: { /* IADD3 / IADD3.X, immediate B */
        unsigned is_x = (unsigned)((high >> 10) & 1u);
        d_add_dst_reg(d, (unsigned)((low >> 16) & 0xffu));
        d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((low >> 24) & 0xffu));
        if (op == 0x210u) {
            d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((low >> 32) & 0xffu));
        }
        d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((high >> 0) & 0xffu));
        if (is_x) {
            unsigned pp = (unsigned)((high >> 23) & 7u);
            unsigned pq = (unsigned)((high >> 13) & 7u);
            /* Pp and Pq are the two carry-in predicates.  Pu and Pv are
             * the two carry-out predicates (bit 32 and bit 33 of the sum). */
            d_add_pred(d->src_p_alu, &d->n_src_p_alu, pp);
            d_add_pred(d->src_p_alu, &d->n_src_p_alu, pq);
            d_add_dst_pred(d, (unsigned)((high >> 17) & 7u));
            d_add_dst_pred(d, (unsigned)((high >> 20) & 7u));
        } else {
            d_add_dst_pred(d, (unsigned)((high >> 17) & 7u));
            d_add_dst_pred(d, (unsigned)((high >> 20) & 7u));
        }
        d->known = 1u;
        break;
    }
    case 0x212u: /* LOP3, register B */
    case 0x812u: /* LOP3, immediate B */
        d_add_dst_reg(d, (unsigned)((low >> 16) & 0xffu));
        d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((low >> 24) & 0xffu));
        if (op == 0x212u) {
            d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((low >> 32) & 0xffu));
        }
        d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((high >> 0) & 0xffu));
        d_add_dst_pred(d, (unsigned)((high >> 17) & 7u));
        d->known = 1u;
        break;
    case 0x816u: /* PRMT */
        d_add_dst_reg(d, (unsigned)((low >> 16) & 0xffu));
        d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((low >> 24) & 0xffu));
        d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((high >> 0) & 0xffu));
        d->known = 1u;
        break;
    case 0x819u: /* SHF */
        d_add_dst_reg(d, (unsigned)((low >> 16) & 0xffu));
        d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((low >> 24) & 0xffu));
        d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((high >> 0) & 0xffu));
        d->known = 1u;
        break;
    case 0x20cu: /* ISETP, register B */
    case 0xa0cu: { /* ISETP, constant-bank B */
        unsigned pout = (unsigned)((high >> 17) & 7u);
        unsigned pout2 = (unsigned)((high >> 20) & 7u);
        unsigned pin = (unsigned)((high >> 23) & 7u);
        d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((low >> 24) & 0xffu));
        if (op == 0x20cu) {
            d_add_reg(d, d->src_reg, &d->n_src_reg, (unsigned)((low >> 32) & 0xffu));
        }
        d_add_pred(d->src_p_alu, &d->n_src_p_alu, pin);
        d_add_dst_pred(d, pout);
        d_add_dst_pred(d, pout2);
        d->known = 1u;
        break;
    }
    case 0x919u: /* S2R */
        /* The destination is variable-latency and is guarded by scoreboard 0
         * plus the consumer's wait mask.  Do not publish a fixed ready cycle. */
        d->min_gap = (uint8_t)g_s2r_gap;
        d->known = 1u;
        break;
    case 0x386u: /* STG */
        d_add_pair(d, d->src_reg, &d->n_src_reg, (unsigned)((low >> 24) & 0xffu));
        d_add_pair(d, d->src_reg, &d->n_src_reg, (unsigned)((low >> 32) & 0xffu));
        d->min_gap = 5u;
        d->known = 1u;
        break;
    case 0x81cu: { /* PLOP3 */
        unsigned pout = (unsigned)((high >> 17) & 7u);
        unsigned pout2 = (unsigned)((high >> 20) & 7u);
        unsigned a = (unsigned)((high >> 23) & 7u);
        unsigned b = (unsigned)((high >> 13) & 7u);
        unsigned c = (unsigned)((high >> 4) & 7u);
        d_add_pred(d->src_p_alu, &d->n_src_p_alu, a);
        d_add_pred(d->src_p_alu, &d->n_src_p_alu, b);
        d_add_pred(d->src_p_alu, &d->n_src_p_alu, c);
        d_add_dst_pred(d, pout);
        d_add_dst_pred(d, pout2);
        d->known = 1u;
        break;
    }
    case 0x947u: /* BRA */
        branch_guard = 1;
        d->min_gap = 5u;
        d->known = 1u;
        break;
    case 0x94du: /* EXIT */
        branch_guard = 1;
        d->min_gap = 5u;
        d->known = 1u;
        break;
    case 0x945u: /* BSSY */
        d->min_gap = 2u;
        d->known = 1u;
        break;
    case 0x941u: /* BSYNC */
        d->min_gap = 5u;
        d->known = 1u;
        break;
    case 0x355u: /* BMOV */
        d->min_gap = 2u;
        d->known = 1u;
        break;
    case 0x918u: /* NOP */
        d->min_gap = 1u;
        d->known = 1u;
        break;
    default:
        break;
    }

    if (d->known && g_op_lat[op] != 0u) {
        d->reg_lat = (uint8_t)g_op_lat[op];
    }

    if (guard != PT) {
        if (branch_guard) {
            d_add_pred4(d->src_p_br, &d->n_src_p_br, guard & 7u);
        } else {
            d_add_pred4(d->src_p_guard, &d->n_src_p_guard, guard & 7u);
        }
    }

    if (d->known) {
        unsigned is_ctrl = (op == 0x386u || op == 0x947u || op == 0x94du ||
                            op == 0x945u || op == 0x941u || op == 0x355u);
        unsigned is_special = (op == 0x919u || op == 0x918u);
        if (g_ctrl_gap != 0u && is_ctrl && d->min_gap < g_ctrl_gap) {
            d->min_gap = (uint8_t)g_ctrl_gap;
        }
        if (g_normal_gap != 0u && !is_ctrl && !is_special &&
            d->min_gap < g_normal_gap) {
            d->min_gap = (uint8_t)g_normal_gap;
        }
    }
}

static void patch_stall_yield(uint64_t *high, unsigned gap)
{
    if (gap < 1u) {
        gap = 1u;
    }
    if (gap > 15u) {
        gap = 15u;
    }
    *high &= ~(0xfULL << 41);
    *high |= (uint64_t)(gap & 0xfu) << 41;
    *high &= ~(1ULL << 45);
    if (gap <= 11u) {
        *high |= 1ULL << 45;
    }
}

static int schedule_code(sass_buf *s)
{
    dep_info *deps;
    uint32_t ready_reg[256];
    uint32_t ready_p_alu[8];
    uint32_t ready_p_guard[8];
    uint32_t ready_p_br[8];
    uint32_t prev_issue = 0;
    unsigned prev_gap = 1;
    size_t i;

    if (s->n == 0u) {
        return 1;
    }
    deps = (dep_info *)calloc(s->n, sizeof(*deps));
    if (deps == NULL) {
        return 0;
    }
    for (i = 0; i < s->n; i++) {
        decode_dep(s->code[2u * i], s->code[2u * i + 1u], &deps[i]);
        if (!deps[i].known) {
            free(deps);
            return 0;
        }
    }

    memset(ready_reg, 0, sizeof(ready_reg));
    memset(ready_p_alu, 0, sizeof(ready_p_alu));
    memset(ready_p_guard, 0, sizeof(ready_p_guard));
    memset(ready_p_br, 0, sizeof(ready_p_br));

    for (i = 0; i < s->n; i++) {
        dep_info *d = &deps[i];
        uint32_t need = 0;
        uint32_t issue;
        unsigned j;

        for (j = 0; j < d->n_src_reg; j++) {
            uint32_t r = ready_reg[d->src_reg[j]];
            if (r > need) {
                need = r;
            }
        }
        for (j = 0; j < d->n_src_p_alu; j++) {
            uint32_t r = ready_p_alu[d->src_p_alu[j]];
            if (r > need) {
                need = r;
            }
        }
        for (j = 0; j < d->n_src_p_guard; j++) {
            uint32_t r = ready_p_guard[d->src_p_guard[j]];
            if (r > need) {
                need = r;
            }
        }
        for (j = 0; j < d->n_src_p_br; j++) {
            uint32_t r = ready_p_br[d->src_p_br[j]];
            if (r > need) {
                need = r;
            }
        }
        if (g_waw) {
            for (j = 0; j < d->n_dst_reg; j++) {
                uint32_t r = ready_reg[d->dst_reg[j]];
                if (r > need) {
                    need = r;
                }
            }
            for (j = 0; j < d->n_dst_pred; j++) {
                uint32_t r = ready_p_alu[d->dst_pred[j]];
                if (r > need) {
                    need = r;
                }
            }
        }

        if (i == 0u) {
            issue = need;
        } else {
            uint32_t gap_floor = prev_gap;
            if (gap_floor < g_min_stall) {
                gap_floor = g_min_stall;
            }
            uint32_t earliest = prev_issue + gap_floor;
            issue = (need > earliest) ? need : earliest;
            patch_stall_yield(&s->code[2u * (i - 1u) + 1u],
                              issue - prev_issue);
        }

        for (j = 0; j < d->n_dst_reg; j++) {
            ready_reg[d->dst_reg[j]] = issue + d->reg_lat;
        }
        for (j = 0; j < d->n_dst_pred; j++) {
            ready_p_alu[d->dst_pred[j]] = issue + g_lat_pred;
            ready_p_guard[d->dst_pred[j]] = issue + g_lat_guard;
            ready_p_br[d->dst_pred[j]] = issue + g_lat_branch;
        }

        prev_issue = issue;
        prev_gap = d->min_gap;
    }
    if (prev_gap < g_min_stall) {
        prev_gap = g_min_stall;
    }
    patch_stall_yield(&s->code[2u * (s->n - 1u) + 1u], prev_gap);
    free(deps);
    return 1;
}


/* ------------------------------------------------------------------ */
/* 64-bit helpers                                                     */
/* ------------------------------------------------------------------ */

static void copy64(sass_buf *s, unsigned dl, unsigned dh,
                   unsigned sl, unsigned sh)
{
    mov_r(s, dl, sl, PT);
    mov_r(s, dh, sh, PT);
}

static void add64(sass_buf *s, unsigned dl, unsigned dh,
                  unsigned al, unsigned ah, unsigned bl, unsigned bh)
{
    iadd3(s, dl, al, bl, RZ, P_CARRY, PT);
    iadd3x(s, dh, ah, bh, RZ, P_CARRY, PT, PT);
}

static void add64_c(sass_buf *s, unsigned dl, unsigned dh,
                    unsigned al, unsigned ah,
                    uint32_t off_lo, uint32_t off_hi)
{
    iadd3_c(s, dl, al, off_lo, RZ, P_CARRY, PT);
    iadd3x_c(s, dh, ah, off_hi, RZ, P_CARRY, PT, PT);
}

static void xor64(sass_buf *s, unsigned dl, unsigned dh,
                  unsigned al, unsigned ah, unsigned bl, unsigned bh)
{
    lop3(s, dl, al, bl, RZ, 0x3c, PT);
    lop3(s, dh, ah, bh, RZ, 0x3c, PT);
}

static void not64(sass_buf *s, unsigned dl, unsigned dh,
                  unsigned al, unsigned ah)
{
    lop3(s, dl, al, RZ, RZ, 0x0f, PT);
    lop3(s, dh, ah, RZ, RZ, 0x0f, PT);
}

static void add64_const(sass_buf *s, unsigned dl, unsigned dh,
                        unsigned al, unsigned ah, uint32_t imm32)
{
    if (g_sass_disable & SD_OLD_XORCONST) {
        mov_i(s, TMP(0), imm32, PT);
        mov_i(s, TMP(1), (imm32 & 0x80000000u) ? 0xffffffffu : 0u, PT);
        add64(s, dl, dh, al, ah, TMP(0), TMP(1));
        return;
    }
    uint32_t hi = (imm32 & 0x80000000u) ? 0xffffffffu : 0u;
    iadd3_imm(s, dl, al, imm32, RZ, P_CARRY, PT);
    iadd3x_imm(s, dh, ah, hi, RZ, P_CARRY, PT, PT);
}

static void xor64_const(sass_buf *s, unsigned dl, unsigned dh,
                        unsigned al, unsigned ah, uint32_t imm32)
{
    if (g_sass_disable & SD_OLD_XORCONST) {
        mov_i(s, TMP(0), imm32, PT);
        mov_i(s, TMP(1), (imm32 & 0x80000000u) ? 0xffffffffu : 0u, PT);
        xor64(s, dl, dh, al, ah, TMP(0), TMP(1));
        return;
    }
    uint32_t hi = (imm32 & 0x80000000u) ? 0xffffffffu : 0u;
    lop3_imm(s, dl, al, imm32, RZ, 0x3c, PT);
    if (hi != 0u) {
        lop3_imm(s, dh, ah, hi, RZ, 0x3c, PT);
    } else if (dh != ah) {
        mov_r(s, dh, ah, PT);
    }
}

/* dst = dst - src, using two's-complement inversion. */
static void sub64(sass_buf *s, unsigned dl, unsigned dh,
                  unsigned al, unsigned ah, unsigned bl, unsigned bh)
{
    if ((g_sass_disable & SD_OLD_MUL) || (g_mul_disable & 1u)) {
        not64(s, TMP(0), TMP(1), bl, bh);
        iadd3(s, dl, al, TMP(0), R_ONE, P_CARRY, PT);
        iadd3x(s, dh, ah, TMP(1), RZ, P_CARRY, PT, PT);
        return;
    }
    /* dst - src = dst + ~src + 1.  The low half uses -Rb (which supplies
     * the +1) and the high half uses ~Rb with the low carry. */
    iadd3_neg_b(s, dl, al, bl, RZ, P_CARRY, PT);
    iadd3x_inv_b(s, dh, ah, bh, RZ, P_CARRY, PT, PT);
}

static void shift_left64(sass_buf *s, unsigned dl, unsigned dh,
                         unsigned al, unsigned ah, unsigned n)
{
    n &= 63u;
    if (n == 0u) {
        copy64(s, dl, dh, al, ah);
        return;
    }
    if (n < 32u) {
        shf(s, TMP(0), al, n, RZ, SHF_L_U32, PT);
        shf(s, TMP(1), al, n, ah, SHF_L_U64_HI, PT);
    } else if (n == 32u) {
        mov_i(s, TMP(0), 0u, PT);
        mov_r(s, TMP(1), al, PT);
    } else {
        mov_i(s, TMP(0), 0u, PT);
        shf(s, TMP(1), al, n - 32u, RZ, SHF_L_U32, PT);
    }
    copy64(s, dl, dh, TMP(0), TMP(1));
}

static void shift_right64(sass_buf *s, unsigned dl, unsigned dh,
                          unsigned al, unsigned ah, unsigned n)
{
    n &= 63u;
    if (n == 0u) {
        copy64(s, dl, dh, al, ah);
        return;
    }
    if (n < 32u) {
        shf(s, TMP(0), al, n, ah, SHF_R_U64, PT);
        shf(s, TMP(1), RZ, n, ah, SHF_R_U32_HI, PT);
    } else if (n == 32u) {
        mov_r(s, TMP(0), ah, PT);
        mov_i(s, TMP(1), 0u, PT);
    } else {
        shf(s, TMP(0), RZ, n - 32u, ah, SHF_R_U32_HI, PT);
        mov_i(s, TMP(1), 0u, PT);
    }
    copy64(s, dl, dh, TMP(0), TMP(1));
}

static void rotl64(sass_buf *s, unsigned dl, unsigned dh,
                   unsigned al, unsigned ah, unsigned n)
{
    n &= 63u;
    if (n == 0u) {
        copy64(s, dl, dh, al, ah);
        return;
    }
    if (!(g_sass_disable & SD_OLD_ROT) && dl == al && dh == ah) {
        /* In-place rotate: write one result half directly into its
         * destination after both halves have consumed the old values. */
        if (n == 32u) {
            mov_r(s, TMP(0), al, PT);
            mov_r(s, dl, ah, PT);
            mov_r(s, dh, TMP(0), PT);
            return;
        }
        if (n == 16u) {
            prmt(s, TMP(0), al, 0x1076u, ah, PT);
            prmt(s, dh, al, 0x5432u, ah, PT);
            mov_r(s, dl, TMP(0), PT);
            return;
        }
        if (n > 32u) {
            unsigned m = 64u - n;
            shf(s, TMP(0), al, m, ah, SHF_R_U64, PT);
            shf(s, TMP(2), RZ, m, ah, SHF_R_U32_HI, PT);
            shf(s, TMP(1), al, 32u - m, RZ, SHF_L_U32, PT);
            lop3(s, dh, TMP(2), TMP(1), RZ, 0xfc, PT);
            mov_r(s, dl, TMP(0), PT);
            return;
        }
        shf(s, TMP(0), al, n, RZ, SHF_L_U32, PT);
        shf(s, TMP(2), RZ, 32u - n, ah, SHF_R_U32_HI, PT);
        lop3(s, TMP(0), TMP(0), TMP(2), RZ, 0xfc, PT);
        shf(s, dh, al, n, ah, SHF_L_U64_HI, PT);
        mov_r(s, dl, TMP(0), PT);
        return;
    }
    if (n == 32u) {
        mov_r(s, TMP(0), ah, PT);
        mov_r(s, TMP(1), al, PT);
        copy64(s, dl, dh, TMP(0), TMP(1));
        return;
    }
    if (n > 32u) {
        /* rotate left n == rotate right (64-n) */
        unsigned m = 64u - n;
        shf(s, TMP(0), al, m, ah, SHF_R_U64, PT);
        shf(s, TMP(2), RZ, m, ah, SHF_R_U32_HI, PT);
        shf(s, TMP(1), al, 32u - m, RZ, SHF_L_U32, PT);
        lop3(s, TMP(1), TMP(2), TMP(1), RZ, 0xfc, PT);
        copy64(s, dl, dh, TMP(0), TMP(1));
        return;
    }
    /* 0 < n < 32 */
    shf(s, TMP(0), al, n, RZ, SHF_L_U32, PT);
    shf(s, TMP(2), RZ, 32u - n, ah, SHF_R_U32_HI, PT);
    lop3(s, TMP(0), TMP(0), TMP(2), RZ, 0xfc, PT);
    shf(s, TMP(1), al, n, ah, SHF_L_U64_HI, PT);
    copy64(s, dl, dh, TMP(0), TMP(1));
}

static void rotr64(sass_buf *s, unsigned dl, unsigned dh,
                   unsigned al, unsigned ah, unsigned n)
{
    n &= 63u;
    if (n == 0u) {
        copy64(s, dl, dh, al, ah);
        return;
    }
    if (!(g_sass_disable & SD_OLD_ROT) && dl == al && dh == ah) {
        if (n == 32u) {
            mov_r(s, TMP(0), al, PT);
            mov_r(s, dl, ah, PT);
            mov_r(s, dh, TMP(0), PT);
            return;
        }
        if (n == 16u) {
            prmt(s, TMP(0), al, 0x5432u, ah, PT);
            prmt(s, dh, al, 0x1076u, ah, PT);
            mov_r(s, dl, TMP(0), PT);
            return;
        }
        if (n > 32u) {
            unsigned m = 64u - n;
            shf(s, TMP(0), al, m, RZ, SHF_L_U32, PT);
            shf(s, TMP(2), RZ, 32u - m, ah, SHF_R_U32_HI, PT);
            lop3(s, TMP(0), TMP(0), TMP(2), RZ, 0xfc, PT);
            shf(s, dh, al, m, ah, SHF_L_U64_HI, PT);
            mov_r(s, dl, TMP(0), PT);
            return;
        }
        shf(s, TMP(0), al, n, ah, SHF_R_U64, PT);
        shf(s, TMP(2), RZ, n, ah, SHF_R_U32_HI, PT);
        shf(s, TMP(1), al, 32u - n, RZ, SHF_L_U32, PT);
        lop3(s, dh, TMP(2), TMP(1), RZ, 0xfc, PT);
        mov_r(s, dl, TMP(0), PT);
        return;
    }
    if (n == 32u) {
        mov_r(s, TMP(0), ah, PT);
        mov_r(s, TMP(1), al, PT);
        copy64(s, dl, dh, TMP(0), TMP(1));
        return;
    }
    if (n > 32u) {
        unsigned m = 64u - n;
        /* rotate right n == rotate left (64-n) */
        shf(s, TMP(0), al, m, RZ, SHF_L_U32, PT);
        shf(s, TMP(2), RZ, 32u - m, ah, SHF_R_U32_HI, PT);
        lop3(s, TMP(0), TMP(0), TMP(2), RZ, 0xfc, PT);
        shf(s, TMP(1), al, m, ah, SHF_L_U64_HI, PT);
        copy64(s, dl, dh, TMP(0), TMP(1));
        return;
    }
    /* 0 < n < 32 */
    shf(s, TMP(0), al, n, ah, SHF_R_U64, PT);
    shf(s, TMP(2), RZ, n, ah, SHF_R_U32_HI, PT);
    shf(s, TMP(1), al, 32u - n, RZ, SHF_L_U32, PT);
    lop3(s, TMP(1), TMP(2), TMP(1), RZ, 0xfc, PT);
    copy64(s, dl, dh, TMP(0), TMP(1));
}

/* dst = low 64 bits of a*b.  Safe when dst aliases a or b. */
static int pair_overlaps(unsigned dl, unsigned dh, unsigned al, unsigned ah,
                         unsigned bl, unsigned bh)
{
    return dl == al || dl == ah || dl == bl || dl == bh ||
           dh == al || dh == ah || dh == bl || dh == bh;
}

static void mul64_lo(sass_buf *s, unsigned dl, unsigned dh,
                     unsigned al, unsigned ah, unsigned bl, unsigned bh)
{
    if (!(g_sass_disable & SD_OLD_MUL) && !(g_mul_disable & 2u) &&
        dh == dl + 1u && !pair_overlaps(dl, dh, al, ah, bl, bh)) {
        /* Write p00 straight into the destination pair and add the cross
         * terms to its high word. */
        imad_wide(s, dl, al, bl, RZ, PT);
        imad(s, TMP(0), al, bh, RZ, PT, 0);
        imad(s, TMP(1), ah, bl, RZ, PT, 0);
        iadd3(s, TMP(2), TMP(0), TMP(1), RZ, P_CARRY, PT);
        iadd3(s, dh, dh, TMP(2), RZ, PT, PT);
        return;
    }
    imad_wide(s, TMP(0), al, bl, RZ, PT); /* p00 = TMP0:TMP1 */
    imad(s, TMP(2), al, bh, RZ, PT, 0);
    imad(s, TMP(3), ah, bl, RZ, PT, 0);
    iadd3(s, TMP(4), TMP(2), TMP(3), RZ, P_CARRY, PT); /* cross low */
    iadd3(s, TMP(5), TMP(1), TMP(4), RZ, P_CARRY, PT);
    mov_r(s, dl, TMP(0), PT);
    mov_r(s, dh, TMP(5), PT);
}

/*
 * dst = high 64 bits of the unsigned product a*b.
 * The computation uses 32x32->64 IMAD.WIDE products and materializes every
 * carry into a register, so it never relies on a carry-out from IADD3.X.
 */
static void mul64_hi_u(sass_buf *s, unsigned dl, unsigned dh,
                       unsigned al, unsigned ah, unsigned bl, unsigned bh)
{
    if ((g_sass_disable & SD_OLD_MUL) || (g_mul_disable & 4u)) {
        imad_wide(s, TMP(0), al, bl, RZ, PT); /* p00 */
        imad_wide(s, TMP(2), al, bh, RZ, PT); /* p01 = TMP2:TMP3 */
        imad_wide(s, TMP(4), ah, bl, RZ, PT); /* p10 = TMP4:TMP5 */
        imad_wide(s, TMP(6), ah, bh, RZ, PT); /* p11 = TMP6:TMP7 */

        iadd3(s, TMP(8), TMP(2), TMP(4), RZ, P_CARRY, PT); /* s_lo */
        mov_r(s, TMP(10), RZ, PT);
        mov_r(s, TMP(10), R_ONE, P_CARRY);
        iadd3(s, TMP(9), TMP(3), TMP(5), TMP(10), P_CARRY2, PT); /* s_hi */

        /* carry out of p00_hi + s_lo */
        iadd3(s, TMP(12), TMP(1), TMP(8), RZ, P_CARRY3, PT);
        mov_r(s, TMP(11), RZ, PT);
        mov_r(s, TMP(11), R_ONE, P_CARRY3);

        iadd3(s, TMP(13), TMP(6), TMP(9), TMP(11), P_CARRY4, PT);
        mov_r(s, TMP(14), RZ, PT);
        mov_r(s, TMP(14), R_ONE, P_CARRY2);
        mov_r(s, TMP(15), RZ, PT);
        mov_r(s, TMP(15), R_ONE, P_CARRY4);
        iadd3(s, TMP(16), TMP(7), TMP(14), TMP(15), P_CARRY, PT);

        mov_r(s, dl, TMP(13), PT);
        mov_r(s, dh, TMP(16), PT);
        return;
    }
    imad_wide(s, TMP(0), al, bl, RZ, PT); /* p00 = TMP0:TMP1 */
    imad_wide(s, TMP(2), al, bh, RZ, PT); /* p01 = TMP2:TMP3 */
    imad_wide(s, TMP(4), ah, bl, RZ, PT); /* p10 = TMP4:TMP5 */
    imad_wide(s, TMP(6), ah, bh, RZ, PT); /* p11 = TMP6:TMP7 */

    /*
     * high64 = p00_hi + p01_lo + p10_lo
     *        + (p01_hi + p10_hi + p11_lo + carry)<<32
     *        + (p11_hi + carry)<<64
     *
     * A three-input sum can carry by 2, but IADD3's predicate only holds
     * one carry bit.  Split the sums so each carry step is binary, then
     * fold the two carry predicates into the high word with IADD3.X.
     */
    iadd3(s, TMP(8), TMP(2), TMP(4), RZ, P_CARRY, PT);
    iadd3x(s, TMP(9), TMP(3), TMP(5), RZ, P_CARRY, P_CARRY2, PT);
    iadd3(s, TMP(10), TMP(1), TMP(8), RZ, P_CARRY3, PT);
    iadd3x(s, dl, TMP(6), TMP(9), RZ, P_CARRY3, P_CARRY4, PT);
    iadd3x(s, dh, TMP(7), RZ, RZ, P_CARRY2, PT, PT);
    iadd3x(s, dh, dh, RZ, RZ, P_CARRY4, PT, PT);
}

/* dst = high 64 bits of the signed product a*b. */
static void mul64_hi_s(sass_buf *s, unsigned dl, unsigned dh,
                       unsigned al, unsigned ah, unsigned bl, unsigned bh)
{
    if ((g_sass_disable & SD_OLD_MUL) || (g_mul_disable & 8u)) {
        mul64_hi_u(s, TMP(17), TMP(18), al, ah, bl, bh);

        isetp(s, ISETP_LT_S32, ah, RZ, P_SIGNA, PT, PT, PT);
        isetp(s, ISETP_LT_S32, bh, RZ, P_SIGNB, PT, PT, PT);
        not64(s, TMP(0), TMP(1), bl, bh);
        not64(s, TMP(2), TMP(3), al, ah);

        /* if (a < 0) high -= b */
        iadd3(s, TMP(17), TMP(17), TMP(0), R_ONE, P_CARRY, P_SIGNA);
        iadd3x(s, TMP(18), TMP(18), TMP(1), RZ, P_CARRY, PT, P_SIGNA);
        /* if (b < 0) high -= a */
        iadd3(s, TMP(17), TMP(17), TMP(2), R_ONE, P_CARRY2, P_SIGNB);
        iadd3x(s, TMP(18), TMP(18), TMP(3), RZ, P_CARRY2, PT, P_SIGNB);

        copy64(s, dl, dh, TMP(17), TMP(18));
        return;
    }
    int overlap = pair_overlaps(dl, dh, al, ah, bl, bh) || dh != dl + 1u;
    unsigned rl = overlap ? TMP(17) : dl;
    unsigned rh = overlap ? TMP(18) : dh;

    /* Compute the unsigned high product, then correct it:
     *   if (a < 0) high -= b;
     *   if (b < 0) high -= a;
     * The subtraction uses IADD3's -Rb and ~Rb modifiers so no separate
     * NOT instructions are needed. */
    mul64_hi_u(s, rl, rh, al, ah, bl, bh);

    isetp(s, ISETP_LT_S32, ah, RZ, P_SIGNA, PT, PT, PT);
    isetp(s, ISETP_LT_S32, bh, RZ, P_SIGNB, PT, PT, PT);

    iadd3_neg_b(s, rl, rl, bl, RZ, P_CARRY, P_SIGNA);
    iadd3x_inv_b(s, rh, rh, bh, RZ, P_CARRY, PT, P_SIGNA);
    iadd3_neg_b(s, rl, rl, al, RZ, P_CARRY2, P_SIGNB);
    iadd3x_inv_b(s, rh, rh, ah, RZ, P_CARRY2, PT, P_SIGNB);

    if (overlap) {
        copy64(s, dl, dh, rl, rh);
    }
}

static void sipround(sass_buf *s)
{
    add64(s, R_V0_LO, R_V0_HI, R_V0_LO, R_V0_HI, R_V1_LO, R_V1_HI);
    add64(s, R_V2_LO, R_V2_HI, R_V2_LO, R_V2_HI, R_V3_LO, R_V3_HI);
    rotl64(s, R_V1_LO, R_V1_HI, R_V1_LO, R_V1_HI, 13);
    rotl64(s, R_V3_LO, R_V3_HI, R_V3_LO, R_V3_HI, 16);
    xor64(s, R_V1_LO, R_V1_HI, R_V1_LO, R_V1_HI, R_V0_LO, R_V0_HI);
    xor64(s, R_V3_LO, R_V3_HI, R_V3_LO, R_V3_HI, R_V2_LO, R_V2_HI);
    rotl64(s, R_V0_LO, R_V0_HI, R_V0_LO, R_V0_HI, 32);
    add64(s, R_V2_LO, R_V2_HI, R_V2_LO, R_V2_HI, R_V1_LO, R_V1_HI);
    add64(s, R_V0_LO, R_V0_HI, R_V0_LO, R_V0_HI, R_V3_LO, R_V3_HI);
    rotl64(s, R_V1_LO, R_V1_HI, R_V1_LO, R_V1_HI, 17);
    rotl64(s, R_V3_LO, R_V3_HI, R_V3_LO, R_V3_HI, 21);
    xor64(s, R_V1_LO, R_V1_HI, R_V1_LO, R_V1_HI, R_V2_LO, R_V2_HI);
    xor64(s, R_V3_LO, R_V3_HI, R_V3_LO, R_V3_HI, R_V0_LO, R_V0_HI);
    rotl64(s, R_V2_LO, R_V2_HI, R_V2_LO, R_V2_HI, 32);
}

static void rreg(unsigned i, unsigned *lo, unsigned *hi)
{
    *lo = R_R0_LO + 2u * i;
    *hi = R_R0_HI + 2u * i;
}

static int emit_hashx_op(sass_buf *s, unsigned op, unsigned dst,
                         unsigned src, uint32_t imm)
{
    unsigned dl, dh, sl, sh;
    rreg(dst, &dl, &dh);
    rreg(src, &sl, &sh);

    switch (op) {
    case 0: /* UMULH_R */
        mul64_hi_u(s, TMP(17), TMP(18), dl, dh, sl, sh);
        copy64(s, dl, dh, TMP(17), TMP(18));
        mov_r(s, R_RES, dl, PT);
        return 0;
    case 1: /* SMULH_R */
        mul64_hi_s(s, dl, dh, dl, dh, sl, sh);
        mov_r(s, R_RES, dl, PT);
        return 0;
    case 2: /* MUL_R */
        mul64_lo(s, dl, dh, dl, dh, sl, sh);
        return 0;
    case 3: /* SUB_R */
        sub64(s, dl, dh, dl, dh, sl, sh);
        return 0;
    case 4: /* XOR_R */
        xor64(s, dl, dh, dl, dh, sl, sh);
        return 0;
    case 5: /* ADD_RS */
        shift_left64(s, TMP(0), TMP(1), sl, sh, imm & 63u);
        add64(s, dl, dh, dl, dh, TMP(0), TMP(1));
        return 0;
    case 6: /* ROR_C */
        rotr64(s, dl, dh, dl, dh, imm & 63u);
        return 0;
    case 7: /* ADD_C */
        add64_const(s, dl, dh, dl, dh, imm);
        return 0;
    case 8: /* XOR_C */
        xor64_const(s, dl, dh, dl, dh, imm);
        return 0;
    default:
        return -1;
    }
}

/* ------------------------------------------------------------------ */
/* Cubin writer                                                       */
/* ------------------------------------------------------------------ */

typedef struct {
    uint8_t *p;
    size_t len;
    size_t cap;
    int oom;
} byte_buf;

static void bb_reserve(byte_buf *b, size_t need)
{
    size_t cap;
    uint8_t *p;
    if (b->oom || b->len + need <= b->cap) {
        return;
    }
    cap = b->cap ? b->cap : 4096u;
    while (cap < b->len + need) {
        cap *= 2u;
    }
    p = (uint8_t *)realloc(b->p, cap);
    if (p == NULL) {
        b->oom = 1;
        return;
    }
    b->p = p;
    b->cap = cap;
}

static void bb_put(byte_buf *b, const void *data, size_t n)
{
    bb_reserve(b, n);
    if (b->oom) {
        return;
    }
    memcpy(b->p + b->len, data, n);
    b->len += n;
}

static void bb_zero(byte_buf *b, size_t n)
{
    bb_reserve(b, n);
    if (b->oom) {
        return;
    }
    memset(b->p + b->len, 0, n);
    b->len += n;
}

static void bb_align(byte_buf *b, size_t align)
{
    size_t rem = b->len % align;
    if (rem != 0u) {
        bb_zero(b, align - rem);
    }
}

static void put_u16(byte_buf *b, uint16_t v)
{
    uint8_t x[2];
    x[0] = (uint8_t)(v & 0xffu);
    x[1] = (uint8_t)((v >> 8) & 0xffu);
    bb_put(b, x, sizeof(x));
}

static void put_u32(byte_buf *b, uint32_t v)
{
    uint8_t x[4];
    x[0] = (uint8_t)(v & 0xffu);
    x[1] = (uint8_t)((v >> 8) & 0xffu);
    x[2] = (uint8_t)((v >> 16) & 0xffu);
    x[3] = (uint8_t)((v >> 24) & 0xffu);
    bb_put(b, x, sizeof(x));
}

static void put_u8(byte_buf *b, uint8_t v)
{
    bb_put(b, &v, sizeof(v));
}

static void put_u64(byte_buf *b, uint64_t v)
{
    put_u32(b, (uint32_t)(v & 0xffffffffu));
    put_u32(b, (uint32_t)(v >> 32));
}

static void put_shdr(byte_buf *b, uint32_t name, uint32_t type,
                     uint64_t flags, uint64_t off, uint64_t size,
                     uint32_t link, uint32_t info, uint64_t align,
                     uint64_t entsize)
{
    put_u32(b, name);
    put_u32(b, type);
    put_u64(b, flags);
    put_u64(b, 0); /* sh_addr */
    put_u64(b, off);
    put_u64(b, size);
    put_u32(b, link);
    put_u32(b, info);
    put_u64(b, align);
    put_u64(b, entsize);
}

static void put_phdr(byte_buf *b, uint32_t type, uint32_t flags,
                     uint64_t off, uint64_t filesz, uint64_t memsz,
                     uint64_t align)
{
    put_u32(b, type);
    put_u32(b, flags);
    put_u64(b, off);
    put_u64(b, 0); /* p_vaddr */
    put_u64(b, 0); /* p_paddr */
    put_u64(b, filesz);
    put_u64(b, memsz);
    put_u64(b, align);
}

/* Write an 8-bit attribute header and its payload. */
static void put_attr_sval(byte_buf *b, uint8_t attr, const uint8_t *payload,
                          size_t n)
{
    uint8_t hdr[4];
    hdr[0] = 0x04; /* EIFMT_SVAL */
    hdr[1] = attr;
    hdr[2] = (uint8_t)(n & 0xffu);
    hdr[3] = (uint8_t)((n >> 8) & 0xffu);
    bb_put(b, hdr, sizeof(hdr));
    bb_put(b, payload, n);
}

static void put_kparam(byte_buf *b, unsigned ordinal, unsigned offset,
                       unsigned size, int is_ptr)
{
    uint8_t p[12];
    uint32_t flags;
    (void)is_ptr;
    flags = ((size / 4u) << 20) | 0x1f000u;
    memset(p, 0, sizeof(p));
    p[4] = (uint8_t)(ordinal & 0xffu);
    p[5] = (uint8_t)((ordinal >> 8) & 0xffu);
    p[6] = (uint8_t)(offset & 0xffu);
    p[7] = (uint8_t)((offset >> 8) & 0xffu);
    p[8] = (uint8_t)(flags & 0xffu);
    p[9] = (uint8_t)((flags >> 8) & 0xffu);
    p[10] = (uint8_t)((flags >> 16) & 0xffu);
    p[11] = (uint8_t)((flags >> 24) & 0xffu);
    put_attr_sval(b, 0x17, p, sizeof(p));
}

/*
 * Build the cubin.  Layout:
 *   ELF header
 *   .shstrtab, .strtab, .symtab
 *   .nv.info, .nv.info.equix_hashx_jit, .nv.constant0.equix_hashx_jit,
 *   .text.equix_hashx_jit
 *   section headers
 *   program headers
 */
static uint8_t *build_cubin(const sass_buf *code, uint32_t early_exit,
                            uint32_t final_exit, size_t *out_len)
{
    static const char shstr[] =
        "\0.shstrtab\0.strtab\0.symtab\0.nv.info\0"
        ".nv.info.equix_hashx_jit\0.nv.constant0.equix_hashx_jit\0"
        ".text.equix_hashx_jit\0";
    static const char strtab[] =
        "\0.text.equix_hashx_jit\0.nv.constant0.equix_hashx_jit\0"
        "equix_hashx_jit\0";
    enum {
        SH_NULL = 0, SH_SHSTR = 1, SH_STR = 2, SH_SYM = 3,
        SH_NVINFO = 4, SH_NVINFO_KERNEL = 5, SH_CONST0 = 6, SH_TEXT = 7,
        SH_COUNT = 8
    };
    enum { SYM_KERNEL = 3, SYM_CONST0 = 2, SYM_TEXT = 1 };
    const size_t code_bytes = code->n * 16u;
    const size_t const0_bytes = 0x190u;
    byte_buf b;
    byte_buf nvinfo, nvinfo_kernel;
    uint64_t off_shstr, off_str, off_sym, off_nvinfo, off_nvinfo_kernel;
    uint64_t off_const0, off_text, off_shoff, off_phoff;
    uint8_t *result = NULL;
    size_t i;
    static const size_t shstr_name_off[SH_COUNT] = {
        0, 1, 11, 19, 27, 36, 61, 91
    };
    static const size_t str_name_off[4] = { 0, 1, 23, 53 };

    memset(&b, 0, sizeof(b));
    memset(&nvinfo, 0, sizeof(nvinfo));
    memset(&nvinfo_kernel, 0, sizeof(nvinfo_kernel));

    /* ELF magic and a placeholder header. */
    {
        static const uint8_t ident[16] = {
            0x7f, 'E', 'L', 'F', 2, 1, 1, 0x33, 7, 0, 0, 0, 0, 0, 0, 0
        };
        bb_put(&b, ident, sizeof(ident));
        put_u16(&b, 2);        /* ET_EXEC */
        put_u16(&b, 190);      /* EM_CUDA */
        put_u32(&b, 0x7c);     /* CUDA 12.4 ELF version field */
        put_u64(&b, 0);        /* entry */
        put_u64(&b, 0);        /* phoff, patched later */
        put_u64(&b, 0);        /* shoff, patched later */
        put_u32(&b, 0x4b054b); /* SM75 flags */
        put_u16(&b, 64);       /* ehsize */
        put_u16(&b, 56);       /* phentsize */
        put_u16(&b, 3);        /* phnum */
        put_u16(&b, 64);       /* shentsize */
        put_u16(&b, SH_COUNT);
        put_u16(&b, SH_SHSTR);
    }

    off_shstr = b.len;
    bb_put(&b, shstr, sizeof(shstr));
    off_str = b.len;
    bb_put(&b, strtab, sizeof(strtab));

    bb_align(&b, 8);
    off_sym = b.len;
    /* symbol 0: null */
    bb_zero(&b, 24);
    /* symbol 1: .text section */
    put_u32(&b, (uint32_t)str_name_off[1]);
    put_u8(&b, 0x03);         /* STT_SECTION | STB_LOCAL */
    put_u8(&b, 0);            /* st_other */
    put_u16(&b, SH_TEXT);     /* st_shndx */
    put_u64(&b, 0);           /* st_value */
    put_u64(&b, 0);           /* st_size */
    /* symbol 2: .nv.constant0 section */
    put_u32(&b, (uint32_t)str_name_off[2]);
    put_u8(&b, 0x03);
    put_u8(&b, 0);
    put_u16(&b, SH_CONST0);
    put_u64(&b, 0);
    put_u64(&b, 0);
    /* symbol 3: kernel function */
    put_u32(&b, (uint32_t)str_name_off[3]);
    put_u8(&b, 0x12);         /* STT_FUNC | STB_GLOBAL */
    put_u8(&b, 0x10);         /* STO_CUDA_ENTRY */
    put_u16(&b, SH_TEXT);
    put_u64(&b, 0);
    put_u64(&b, code_bytes);

    /* .nv.info */
    {
        uint8_t p[8];
        uint32_t v;
        memset(p, 0, sizeof(p));
        v = (uint32_t)SYM_KERNEL;
        memcpy(p, &v, 4);
        v = NUM_REGS;
        memcpy(p + 4, &v, 4);
        put_attr_sval(&nvinfo, 0x2f, p, sizeof(p)); /* EIATTR_REGCOUNT */
        memset(p, 0, sizeof(p));
        v = (uint32_t)SYM_KERNEL;
        memcpy(p, &v, 4);
        put_attr_sval(&nvinfo, 0x12, p, sizeof(p)); /* stack size */
        put_attr_sval(&nvinfo, 0x11, p, sizeof(p)); /* frame size */
        put_attr_sval(&nvinfo, 0x12, p, sizeof(p));
    }
    bb_align(&b, 4);
    off_nvinfo = b.len;
    bb_put(&b, nvinfo.p, nvinfo.len);

    /* .nv.info.equix_hashx_jit */
    {
        uint8_t p[8];
        uint32_t v;
        memset(p, 0, sizeof(p));
        v = 1u;
        memcpy(p, &v, 4);
        put_attr_sval(&nvinfo_kernel, 0x36, p, 4);
        memset(p, 0, sizeof(p));
        v = 0x7cu;
        memcpy(p, &v, 4);
        put_attr_sval(&nvinfo_kernel, 0x37, p, 4);

        /* EIATTR_PARAM_CBANK */
        memset(p, 0, sizeof(p));
        v = (uint32_t)SYM_CONST0;
        memcpy(p, &v, 4);
        p[4] = 0x60;
        p[5] = 0x01;
        p[6] = 0x30;
        p[7] = 0x00;
        put_attr_sval(&nvinfo_kernel, 0x0a, p, sizeof(p));

        /* EIATTR_CBANK_PARAM_SIZE */
        {
            uint8_t q[4];
            q[0] = 0x03;
            q[1] = 0x19;
            q[2] = 0x30;
            q[3] = 0x00;
            bb_put(&nvinfo_kernel, q, sizeof(q));
        }

        put_kparam(&nvinfo_kernel, 0, 0, 8, 1);
        put_kparam(&nvinfo_kernel, 1, 8, 8, 1);
        put_kparam(&nvinfo_kernel, 2, 16, 8, 1);
        put_kparam(&nvinfo_kernel, 3, 24, 8, 1);
        put_kparam(&nvinfo_kernel, 4, 32, 8, 1);
        put_kparam(&nvinfo_kernel, 5, 40, 4, 0);
        put_kparam(&nvinfo_kernel, 6, 44, 4, 0);

        /* EIATTR_MAXREG_COUNT */
        {
            uint8_t q[4];
            q[0] = 0x03;
            q[1] = 0x1b;
            q[2] = 0xff;
            q[3] = 0x00;
            bb_put(&nvinfo_kernel, q, sizeof(q));
        }
        /* EIATTR_EXIT_INSTR_OFFSETS: early exit and final exit */
        {
            uint8_t q[12];
            memset(q, 0, sizeof(q));
            q[0] = 0x04;
            q[1] = 0x1c;
            q[2] = 0x08;
            q[3] = 0x00;
            memcpy(q + 4, &early_exit, 4);
            memcpy(q + 8, &final_exit, 4);
            bb_put(&nvinfo_kernel, q, sizeof(q));
        }
        /* EIATTR_CTAIDZ_USED?  ptxas emits 0x1e = 0. */
        {
            uint8_t q[8];
            memset(q, 0, sizeof(q));
            q[0] = 0x04;
            q[1] = 0x1e;
            q[2] = 0x04;
            q[3] = 0x00;
            bb_put(&nvinfo_kernel, q, sizeof(q));
        }
    }
    bb_align(&b, 4);
    off_nvinfo_kernel = b.len;
    bb_put(&b, nvinfo_kernel.p, nvinfo_kernel.len);

    bb_align(&b, 4);
    off_const0 = b.len;
    bb_zero(&b, const0_bytes);

    bb_align(&b, 128);
    off_text = b.len;
    for (i = 0; i < code->n; i++) {
        put_u64(&b, code->code[2u * i]);
        put_u64(&b, code->code[2u * i + 1u]);
    }

    bb_align(&b, 8);
    off_shoff = b.len;
    /* section headers */
    put_shdr(&b, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    put_shdr(&b, (uint32_t)shstr_name_off[SH_SHSTR], 3, 0,
             off_shstr, sizeof(shstr), 0, 0, 1, 0);
    put_shdr(&b, (uint32_t)shstr_name_off[SH_STR], 3, 0,
             off_str, sizeof(strtab), 0, 0, 1, 0);
    put_shdr(&b, (uint32_t)shstr_name_off[SH_SYM], 2, 0,
             off_sym, 4u * 24u, SH_STR, SYM_KERNEL, 8, 24);
    put_shdr(&b, (uint32_t)shstr_name_off[SH_NVINFO], 0x70000000u, 0,
             off_nvinfo, nvinfo.len, SH_SYM, 0, 4, 0);
    put_shdr(&b, (uint32_t)shstr_name_off[SH_NVINFO_KERNEL],
             0x70000000u, 0x40, off_nvinfo_kernel, nvinfo_kernel.len,
             SH_SYM, SH_TEXT, 4, 0);
    put_shdr(&b, (uint32_t)shstr_name_off[SH_CONST0], 1, 0x42,
             off_const0, const0_bytes, 0, SH_TEXT, 4, 0);
    put_shdr(&b, (uint32_t)shstr_name_off[SH_TEXT], 1, 6,
             off_text, code_bytes, SH_SYM,
             (NUM_REGS << 24) | (uint32_t)SYM_KERNEL, 128, 0);

    bb_align(&b, 8);
    off_phoff = b.len;
    put_phdr(&b, 6, 5, off_phoff, 3u * 56u, 3u * 56u, 8);
    put_phdr(&b, 1, 5, off_const0,
             (off_text + code_bytes) - off_const0,
             (off_text + code_bytes) - off_const0, 8);
    put_phdr(&b, 1, 5, off_phoff, 3u * 56u, 3u * 56u, 8);

    /* Patch e_phoff/e_shoff. */
    {
        uint8_t *p = b.p + 32;
        uint64_t v = off_phoff;
        for (i = 0; i < 8; i++) {
            p[i] = (uint8_t)((v >> (8u * i)) & 0xffu);
        }
        p = b.p + 40;
        v = off_shoff;
        for (i = 0; i < 8; i++) {
            p[i] = (uint8_t)((v >> (8u * i)) & 0xffu);
        }
    }

    if (b.oom || nvinfo.oom || nvinfo_kernel.oom) {
        goto done;
    }
    result = b.p;
    b.p = NULL;
    if (out_len != NULL) {
        *out_len = b.len;
    }
done:
    free(b.p);
    free(nvinfo.p);
    free(nvinfo_kernel.p);
    return result;
}

/* ------------------------------------------------------------------ */
/* Kernel generator                                                   */
/* ------------------------------------------------------------------ */

char *equix_hashx_sass_generate(const uint64_t keys[4],
                                const uint64_t prog[512],
                                size_t *out_len)
{
    sass_buf s;
    uint32_t target_addr = 0;
    int have_target = 0;
    size_t bssy_index = 0;
    int have_bssy = 0;
    size_t early_exit_index = 0, final_exit_index = 0;
    size_t i, j;
    uint8_t *cubin = NULL;
    size_t cubin_len = 0;
    (void)keys;

    if (prog == NULL) {
        return NULL;
    }
    g_sass_disable = sass_disable_from_env();
    sass_load_schedule_params();
    memset(&s, 0, sizeof(s));

    /* --- prologue: thread/block index and kernel parameters --- */
    s2r(&s, 0, 0x21); /* SR_TID.X */
    s2r(&s, 1, 0x25); /* SR_CTAID.X */

    /* Load the four SipHash keys directly into the v registers.  This avoids
     * keeping eight key GPRs live across the 512 HashX instructions. */
    mov_c(&s, R_V0_LO, 0x160, PT);
    mov_c(&s, R_V0_HI, 0x164, PT);
    mov_c(&s, R_V1_LO, 0x168, PT);
    mov_c(&s, R_V1_HI, 0x16c, PT);
    mov_c(&s, R_V2_LO, 0x170, PT);
    mov_c(&s, R_V2_HI, 0x174, PT);
    mov_c(&s, R_V3_LO, 0x178, PT);
    mov_c(&s, R_V3_HI, 0x17c, PT);

    /* idx = ctaid * blockDim.x + tid.  Wait on S2R scoreboard 0 at the
     * first consumer of TID/CTAID. */
    if (g_sass_disable & SD_OLD_PROLOGUE) {
        mov_c(&s, R_SCRATCH, 0x0, PT);
        imad(&s, 0, 1, R_SCRATCH, 0, PT, 1);
        mov_c(&s, R_RES, 0x18c, PT);
        isetp(&s, ISETP_GE_U32, 0, R_RES, P_CARRY, PT, PT, PT);
        early_exit_index = s.n;
        exit_(&s, P_CARRY);
        mov_c(&s, R_NONCE, 0x188, PT);
        iadd3(&s, R_NONCE, 0, R_NONCE, RZ, P_CARRY, PT);
    } else {
        imad_c(&s, 0, 1, 0x0, 0, PT, 1);
        isetp_c(&s, ISETP_GE_U32, 0, 0x18c, P_CARRY, PT, PT, PT);
        early_exit_index = s.n;
        exit_(&s, P_CARRY);
        iadd3_c(&s, R_NONCE, 0, 0x188, RZ, P_CARRY, PT);
    }
    mov_r(&s, R_POS, 0, PT);

    mov_i(&s, R_ONE, 1, PT);
    mov_i(&s, R_EIGHT, 8, PT);
    mov_i(&s, R_RES, 0, PT);

    if (g_sass_disable & SD_EARLY_SENTINEL) {
        mov_c(&s, TMP(4), 0x180, PT);
        mov_c(&s, TMP(5), 0x184, PT);
        imad_wide(&s, TMP(2), R_POS, R_EIGHT, TMP(4), PT);
        mov_i(&s, TMP(0), 0xdeadbeefu, PT);
        mov_i(&s, TMP(1), 0xcafebabbu, PT);
        stg64(&s, TMP(2), TMP(0), PT);
    }

    /* --- HashX register expansion: SipHash-2-4 --- */
    if (g_sass_disable & SD_OLD_SIPCONST) {
        mov_i(&s, TMP(0), 0xee, PT);
        mov_i(&s, TMP(1), 0, PT);
        xor64(&s, R_V1_LO, R_V1_HI, R_V1_LO, R_V1_HI, TMP(0), TMP(1));
    } else {
        lop3_imm(&s, R_V1_LO, R_V1_LO, 0xee, RZ, 0x3c, PT);
    }
    lop3(&s, R_V3_LO, R_V3_LO, R_NONCE, RZ, 0x3c, PT);

    for (j = 0; j < 2; j++) {
        sipround(&s);
    }
    lop3(&s, R_V0_LO, R_V0_LO, R_NONCE, RZ, 0x3c, PT);
    if (g_sass_disable & SD_OLD_SIPCONST) {
        mov_i(&s, TMP(0), 0xee, PT);
        mov_i(&s, TMP(1), 0, PT);
        xor64(&s, R_V2_LO, R_V2_HI, R_V2_LO, R_V2_HI, TMP(0), TMP(1));
    } else {
        lop3_imm(&s, R_V2_LO, R_V2_LO, 0xee, RZ, 0x3c, PT);
    }
    for (j = 0; j < 4; j++) {
        sipround(&s);
    }
    copy64(&s, R_R0_LO, R_R0_HI, R_V0_LO, R_V0_HI);
    copy64(&s, R_R1_LO, R_R1_HI, R_V1_LO, R_V1_HI);
    copy64(&s, R_R2_LO, R_R2_HI, R_V2_LO, R_V2_HI);
    copy64(&s, R_R3_LO, R_R3_HI, R_V3_LO, R_V3_HI);

    if (g_sass_disable & SD_OLD_SIPCONST) {
        mov_i(&s, TMP(0), 0xdd, PT);
        mov_i(&s, TMP(1), 0, PT);
        xor64(&s, R_V1_LO, R_V1_HI, R_V1_LO, R_V1_HI, TMP(0), TMP(1));
    } else {
        lop3_imm(&s, R_V1_LO, R_V1_LO, 0xdd, RZ, 0x3c, PT);
    }
    for (j = 0; j < 4; j++) {
        sipround(&s);
    }
    copy64(&s, R_R4_LO, R_R4_HI, R_V0_LO, R_V0_HI);
    copy64(&s, R_R5_LO, R_R5_HI, R_V1_LO, R_V1_HI);
    copy64(&s, R_R6_LO, R_R6_HI, R_V2_LO, R_V2_HI);
    copy64(&s, R_R7_LO, R_R7_HI, R_V3_LO, R_V3_HI);

    mov_i(&s, R_RES, 0, PT);
    plop3_true(&s, P_PBE);

    /* --- the 512 HashX instructions, specialized into straight-line SASS --- */
    for (i = 0; i < 512u; i++) {
        uint64_t ins = prog[i];
        unsigned op = (unsigned)(ins & 0xffu);
        unsigned dst = (unsigned)((ins >> 8) & 7u);
        unsigned src = (unsigned)((ins >> 11) & 7u);
        uint32_t imm = (uint32_t)(ins >> 14);

        if (op == 9u) { /* TARGET */
            if (g_sass_disable & SD_NO_BSSY) {
                target_addr = (uint32_t)(s.n * 16u);
                have_target = 1;
                continue;
            }
            if (have_bssy) {
                uint32_t target;
                int32_t off;
                bsync(&s);
                target = (uint32_t)(s.n * 16u);
                off = (int32_t)((int64_t)target -
                                ((int64_t)bssy_index * 16 + 16));
                s.code[2u * bssy_index] =
                    field(s.code[2u * bssy_index], 32, 32, (uint32_t)off);
                have_bssy = 0;
            }
            bmov_clear(&s);
            bssy_index = s.n;
            bssy(&s, 0);
            have_bssy = 1;
            target_addr = (uint32_t)(s.n * 16u);
            have_target = 1;
            continue;
        }
        if (op == 10u) { /* BRANCH */
            size_t bra_index;
            int32_t off;
            if (!have_target ||
                (!(g_sass_disable & SD_NO_BSSY) && !have_bssy)) {
                goto fail;
            }
            if (g_sass_disable & SD_OLD_BRANCH) {
                mov_i(&s, TMP(1), imm, PT);
                lop3(&s, TMP(0), R_RES, TMP(1), RZ, 0xc0, PT);
                isetp(&s, ISETP_NE_U32, TMP(0), RZ, P_SIGNA, PT, PT, PT);
            } else {
                lop3_imm_pred(&s, P_SIGNA, RZ, R_RES, imm, RZ, 0xc0, PT);
            }
            plop3_not_and(&s, P_SIGNB, P_SIGNA, P_PBE);
            plop3_not_and(&s, P_PBE, P_SIGNB, P_PBE);
            bra_index = s.n;
            off = (int32_t)((int64_t)target_addr -
                            ((int64_t)bra_index * 16 + 16));
            bra(&s, off, P_SIGNB);
            if (g_sass_disable & SD_NO_BSSY) {
                continue;
            }
            bsync(&s);
            {
                uint32_t target = (uint32_t)(s.n * 16u);
                int32_t boff = (int32_t)((int64_t)target -
                                         ((int64_t)bssy_index * 16 + 16));
                s.code[2u * bssy_index] =
                    field(s.code[2u * bssy_index], 32, 32, (uint32_t)boff);
            }
            have_bssy = 0;
            continue;
        }
        if (emit_hashx_op(&s, op, dst, src, imm) != 0) {
            goto fail;
        }
    }

    if (have_bssy) {
        uint32_t target;
        int32_t off;
        bsync(&s);
        target = (uint32_t)(s.n * 16u);
        off = (int32_t)((int64_t)target -
                        ((int64_t)bssy_index * 16 + 16));
        s.code[2u * bssy_index] =
            field(s.code[2u * bssy_index], 32, 32, (uint32_t)off);
        have_bssy = 0;
    }

    /* --- finalisation: feed-forward, two SipRounds, xor halves --- */
    if (g_sass_disable & SD_OLD_KEYADD) {
        mov_c(&s, TMP(0), 0x160, PT);
        mov_c(&s, TMP(1), 0x164, PT);
        add64(&s, R_R0_LO, R_R0_HI, R_R0_LO, R_R0_HI, TMP(0), TMP(1));
        mov_c(&s, TMP(0), 0x168, PT);
        mov_c(&s, TMP(1), 0x16c, PT);
        add64(&s, R_R1_LO, R_R1_HI, R_R1_LO, R_R1_HI, TMP(0), TMP(1));
        mov_c(&s, TMP(0), 0x170, PT);
        mov_c(&s, TMP(1), 0x174, PT);
        add64(&s, R_R6_LO, R_R6_HI, R_R6_LO, R_R6_HI, TMP(0), TMP(1));
        mov_c(&s, TMP(0), 0x178, PT);
        mov_c(&s, TMP(1), 0x17c, PT);
        add64(&s, R_R7_LO, R_R7_HI, R_R7_LO, R_R7_HI, TMP(0), TMP(1));
    } else {
        add64_c(&s, R_R0_LO, R_R0_HI, R_R0_LO, R_R0_HI, 0x160, 0x164);
        add64_c(&s, R_R1_LO, R_R1_HI, R_R1_LO, R_R1_HI, 0x168, 0x16c);
        add64_c(&s, R_R6_LO, R_R6_HI, R_R6_LO, R_R6_HI, 0x170, 0x174);
        add64_c(&s, R_R7_LO, R_R7_HI, R_R7_LO, R_R7_HI, 0x178, 0x17c);
    }

    /* Tor finalization: one SipRound on each half of the state. */
    copy64(&s, R_V0_LO, R_V0_HI, R_R0_LO, R_R0_HI);
    copy64(&s, R_V1_LO, R_V1_HI, R_R1_LO, R_R1_HI);
    copy64(&s, R_V2_LO, R_V2_HI, R_R2_LO, R_R2_HI);
    copy64(&s, R_V3_LO, R_V3_HI, R_R3_LO, R_R3_HI);
    sipround(&s);
    copy64(&s, R_R0_LO, R_R0_HI, R_V0_LO, R_V0_HI);
    copy64(&s, R_R1_LO, R_R1_HI, R_V1_LO, R_V1_HI);
    copy64(&s, R_R2_LO, R_R2_HI, R_V2_LO, R_V2_HI);
    copy64(&s, R_R3_LO, R_R3_HI, R_V3_LO, R_V3_HI);

    copy64(&s, R_V0_LO, R_V0_HI, R_R4_LO, R_R4_HI);
    copy64(&s, R_V1_LO, R_V1_HI, R_R5_LO, R_R5_HI);
    copy64(&s, R_V2_LO, R_V2_HI, R_R6_LO, R_R6_HI);
    copy64(&s, R_V3_LO, R_V3_HI, R_R7_LO, R_R7_HI);
    sipround(&s);
    copy64(&s, R_R4_LO, R_R4_HI, R_V0_LO, R_V0_HI);
    copy64(&s, R_R5_LO, R_R5_HI, R_V1_LO, R_V1_HI);
    copy64(&s, R_R6_LO, R_R6_HI, R_V2_LO, R_V2_HI);
    copy64(&s, R_R7_LO, R_R7_HI, R_V3_LO, R_V3_HI);

    xor64(&s, TMP(0), TMP(1), R_R0_LO, R_R0_HI, R_R4_LO, R_R4_HI);
    if (g_sass_disable & SD_OLD_ADDR) {
        mov_c(&s, TMP(4), 0x180, PT);
        mov_c(&s, TMP(5), 0x184, PT);
        imad_wide(&s, TMP(2), R_POS, R_EIGHT, TMP(4), PT);
    } else {
        imad_wide_c(&s, TMP(2), R_POS, R_EIGHT, 0x180, PT);
    }
    stg64(&s, TMP(2), TMP(0), PT);

    final_exit_index = s.n;
    exit_(&s, PT);

    /* Pad the text section to a 128-byte boundary. */
    while ((s.n & 7u) != 0u) {
        nop(&s);
    }

    /* Rewrite stalls/yield from the conservative default into a
     * dependency-aware schedule.  If an unknown form is encountered, keep
     * the conservative control words instead of risking a miscompile. */
    if (!s.oom && !(g_sass_disable & SD_NOSCHED)) {
        (void)schedule_code(&s);
    }

    if (s.oom) {
        goto fail;
    }

    cubin = build_cubin(&s,
                        (uint32_t)(early_exit_index * 16u),
                        (uint32_t)(final_exit_index * 16u),
                        &cubin_len);
    if (cubin == NULL) {
        goto fail;
    }
    if (out_len != NULL) {
        *out_len = cubin_len;
    }
    free(s.code);
    return (char *)cubin;

fail:
    free(s.code);
    return NULL;
}

void equix_hashx_sass_free(char *cubin)
{
    free(cubin);
}
