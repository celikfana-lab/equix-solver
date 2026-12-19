# Direct SM75 SASS Scheduler and Carry Semantics

This document describes the scheduler used by the direct SM75 SASS emitter in
`src/sass_jit.c`, the fixed-latency model it enforces, the SM75 instruction
hazards that were found while bringing the direct-SASS kernels up on a Tesla
T4, the diagnostic environment variables, and the GPU validation procedure.

For the full SM75 instruction/encoding inventory, see
[TURING_SASS_ISA.md](TURING_SASS_ISA.md). This file is specifically about the
scheduler, hazards, and carry-predicate semantics used by this repository.

## Design invariants

The emitter produces a fixed instruction sequence. The scheduler does **not**
reorder instructions; it only rewrites the stall/yield bits of the 128-bit
control word and enforces minimum issue gaps for dependencies.

Relevant instruction-word fields:

| Bits | Meaning |
|---:|---|
| 0–11 | opcode / form |
| 12–14 | guard predicate (`P0`–`P6`) |
| 15 | guard negation |
| 16–23 | `Rd` |
| 24–31 | `Ra` |
| 32–39 | `Rb` (or immediate/form field) |
| 64–71 | `Rc` |
| 81–86 | `IADD3`/`IADD3.X` carry outputs `Pu`, `Pv` |
| 87–90 | `IADD3.X` carry input `Pp` and its negation bit |
| 77–80 | `IADD3.X` carry input `Pq` and its negation bit |
| 105–108 | stall (`1`–`15`) |
| 109 | yield |
| 110–112 | write scoreboard |
| 113–115 | read scoreboard |
| 116–121 | wait mask |
| 122–125 | reuse flags |

The control word is written by `patch_stall_yield()`:

- stall is clamped to `1..15`;
- `yield=1` for gaps of `<= 11` cycles, `yield=0` for `12..15`;
- all other control bits (scoreboards, wait mask, reuse) are preserved.

A single stall field cannot encode a gap longer than 15 cycles. If a future
dependency needs more than 15 cycles, the emitter must either split it across
independent instructions or the scheduler must be extended to insert filler
`NOP`s or independent instructions. All current latencies fit in one field.

The kernel references at most `R39` and declares `NUM_REGS = 48`. On SM75 every
ptxas cubin declares `REGCOUNT = highest_used_register + 3`, and touching one of
the top two declared registers can raise `CUDA_ERROR_ILLEGAL_INSTRUCTION`.
Keeping the declaration at 48 leaves that headroom and preserves the occupancy
bucket for 256-thread blocks.

`S2R` is treated as variable-latency rather than fixed-latency:

- the two `S2R` instructions write scoreboard 0;
- the first consumer (`IMAD R0, ...`) carries wait-mask bit 1;
- the scheduler does not publish a fixed ready time for the `S2R`
  destination registers;
- the scheduler preserves the wait mask and never changes it.

`EQUIX_SASS_S2R_GAP` exists for diagnostics, but the final failures were not
caused by `S2R` spacing.

## Fixed-latency model

The scheduler uses a conservative fixed-latency model. Constants are defined
near the scheduler in `src/sass_jit.c`:

| Dependency | Constant | Default | Instructions / fields |
|---|---|---:|---|
| Normal ALU / immediate or constant move result | `LAT_ALU` | 6 | `MOV` imm/const (`0x802`/`0xa02`), `IMAD`, `IADD3`, `LOP3`, `PRMT`, `SHF` |
| Register-to-register `MOV` result | `LAT_MOV_REG` | 10 | `MOV` reg (`0x202`) |
| Wide multiply result / pair | `LAT_WIDE` | 8 | `IMAD.WIDE.U32` destination and C pair |
| Predicate used as ALU data or carry | `LAT_PRED` | 4 | `PLOP3` inputs, `ISETP` predicate in, `IADD3.X` carry inputs |
| Predicate used as an ALU guard | `LAT_GUARD` | 12 | `@P` guard on non-branch instructions |
| Predicate used as branch/exit guard | `LAT_BRANCH` | 14 | `BRA`, `EXIT` guards |
| Default instruction minimum gap | per-class | 1 | `MOV`/ALU/NOP |
| `BSSY` / `BMOV` minimum gap | per-class | 2 | convergence setup |
| `BRA` / `EXIT` / `BSYNC` / `STG` minimum gap | per-class | 5 | control and store |

The two non-obvious parts of the model are the register-`MOV` latency and the
split between predicate-data latency and guard latency.

### Why register-to-register `MOV` is 10 cycles

In the SM75 ptxas output examined during bring-up, a plain
`MOV Rd, Rb` result was not consumed by the next dependent instruction until
at least 10 cycles later. Immediate and constant moves are different: the
model keeps them at the normal 6-cycle ALU latency. The scheduler therefore
selects `LAT_MOV_REG` for opcode `0x202` and leaves `0x802`/`0xa02` on the
normal ALU model.

This was one of the final correctness blockers: with register `MOV` treated as
a 6-cycle instruction, almost every optimized kernel produced the wrong hash
even though the emitted instruction stream was semantically correct.

### Why write-after-write (WAW) tracking is required

The scheduler enforces read-after-write (RAW), guard-predicate, and
write-after-write dependencies.

The WAW case is required by the SMULH sign-correction path, which uses a
conditional select built from two moves to the same destination register:

```text
MOV        Rd, RZ
@P<sign>   MOV Rd, R<corrected>
```

If the second write issues before the first write has completed, the earlier
zeroing move can clobber the conditional result (or vice versa). The scheduler
therefore checks the previous writer's ready time when an instruction writes a
register or predicate that has already been written.

`EQUIX_SASS_WAW` is enabled by default. Setting it to `0` disables the WAW check
for diagnosis only; it is not a production configuration.

### Predicate data latency versus guard latency

Predicate results are used in two different ways:

1. **As data or carry inputs** (`PLOP3` inputs, `ISETP` predicate input,
   `IADD3.X` carry-in predicates): modeled at 4 cycles. This matches ptxas's
   minimum predicate-data gaps, including `IADD3` carry-out to `IADD3.X`
   carry-in gaps of 4 cycles.
2. **As an instruction guard** (`@P IADD3`, `@P IADD3.X`, etc.): modeled at
   12 cycles. The new `mul64_hi_s` sequence places `ISETP` immediately before
   guarded `IADD3`/`IADD3.X` instructions. A GPU sweep showed that 10 cycles was
   still wrong while 11 cycles passed; 12 is used for margin.
3. **As a branch/exit guard**: modeled at 14 cycles. ptxas schedules
   `PLOP3 -> BRA` guards at a minimum of 14 cycles in the inspected hashx
   output, and an early-exit `ISETP -> EXIT` guard at 12 cycles. `LAT_BRANCH` is
   used for both `BRA` and `EXIT`; 14 covers both.

The guard latency being separate from the data-predicate latency is important
for performance: a predicate used as a carry input does not need to wait 12
cycles.

### Dependency extraction

`decode_dep()` extracts, for each instruction:

- GPR sources and destinations, including both registers of an
  `IMAD.WIDE.U32` destination/C pair and both registers of the `STG.E.64`
  address and data pairs;
- predicate outputs (`ISETP`, `PLOP3`, `LOP3` predicate result, `IADD3`
  `Pu`/`Pv`, `IADD3.X` `Pu`/`Pv`);
- predicate inputs, including the guard;
- instruction-specific minimum gaps.

The scheduler is strictly in-order. It does not model memory ordering or
loop-carried dependencies explicitly; the HashX program orders state updates
before the branch-condition sequence, so the branch-condition instructions
provide the distance across the backward branch. If future code changes move
live state updates across a branch, the scheduler model should be extended.

## `IADD3.X` predicate semantics (important)

This was the subtlest bug in the direct-SASS bring-up.

The SM75 `IADD3.X` form has four predicate operands:

```text
IADD3.X Rd, Pu, Pv, Ra, Rb, Rc, Pp, Pq
```

`nvdisasm` omits predicate fields whose value is `PT`. Absolute SM75 bit
positions (from the Rosetta/DocumentSASS encoding) are:

| Operand | Absolute bits | High-word bits | Role |
|---|---:|---:|---|
| `Pu` | 83..81 | 19..17 | first carry-out (sum bit 32) |
| `Pv` | 86..84 | 22..20 | second carry-out (sum bit 33) |
| `Pp` | 89..87 | 25..23 | first carry-in |
| `Pp@not` | 90 | 26 | `Pp` negation bit |
| `Pq` | 79..77 | 15..13 | second carry-in |
| `Pq@not` | 80 | 16 | `Pq` negation bit |

For the non-`X` `IADD3` form, `Pu` and `Pv` are the two carry outputs and the
`Pp`/`Pq` fields are fixed unused `PT` values.

The correct way to consume and produce a carry with `IADD3.X` is therefore:

- put the **carry-in** predicate in `Pp` (or `Pq`);
- put the **carry-out** predicate in `Pu` (or `Pv`);
- leave `Pq` as `!PT` (false) when a second carry-in is not needed.

A previous version of the emitter placed the carry-out in `Pq` and left `Pu`
and `Pv` as discarded `PT`. That silently discarded the carry. The following
instruction then read a stale predicate as its carry-in. On the CPU interpreter
the instruction stream still matched Tor, because the interpreter had the same
wrong assumption about which field was the carry-out. On the T4 the high
multiply of `mul64_hi_u` lost its carries and every hash was wrong.

The current helpers are:

- `iadd3x()` / `iadd3x_inv_b()` / `iadd3x_c()` / `iadd3x_imm()` place the
  requested carry-out in `Pu`, leave `Pv` as `PT`, place the carry-in in `Pp`,
  and set `Pq = !PT` (false second carry-in).
- The scheduler decodes `Pp` and `Pq` as predicate sources and `Pu` and `Pv` as
  predicate destinations.
- `mul64_hi_u` uses `P_CARRY2` and `P_CARRY4` as `IADD3.X` carry-outs, so those
  predicates are written through `Pu`.

Two external references were useful for confirming the field layout:

- [nvaa `SASS.md`](https://github.com/trbauer/nvaa/blob/master/SASS.md)
- [IADD3 Binary Encoding Breakdown](https://handmade.network/p/691/ampitup/blog/p/9034-iadd3_binary_encoding_breakdown)

### PTX validation pitfall

While validating the carry model with ptxas, note that in PTX:

```text
addc.u32 d, a, b;       // adds the current carry-in; does NOT write carry-out
addc.cc.u32 d, a, b;    // adds carry-in and writes the carry-out
```

A chain of `addc.u32` instructions without `.cc` reuses the carry from the
original `add.cc` instruction. ptxas correctly lowers that to
`IADD3.X ..., P0, !PT` with `P0` as a carry-in and discarded carry-out; it does
not imply that `P0` is updated in place. Use `addc.cc.u32` on intermediate words
when constructing a true multi-word carry chain.

## Control flow and convergence

Each HashX branch region uses `BMOV.32.CLEAR`, `BSSY`, the region body, a branch
condition, `BRA`, and `BSYNC`. The scheduler enforces these minimum gaps:

- `BSSY` / `BMOV`: 2 cycles;
- `BSYNC` / `BRA` / `EXIT` / `STG`: 5 cycles;
- `NOP`: 1 cycle.

The earlier "missing stores" symptom was tested by disabling `BSSY`/`BSYNC`
(`EQUIX_SASS_DISABLE` bit `0x200`). It remained identical with `BSSY`/`BSYNC`
removed, so convergence was not the cause. The missing stores were caused by
the early-exit guard (`ISETP -> @P0 EXIT`) being issued too soon. Keeping the
branch/exit guard at 14 cycles and the separate guard model fixes that.

## Multiply paths and scheduler interaction

The optimized multiply routines are the most demanding scheduler users:

- `mul64_hi_u` uses `IMAD.WIDE.U32` products followed by `IADD3` / `IADD3.X`
  carry chains. Carries are passed via `Pp` and captured through `Pu`; WAW
  tracking orders writes to the same GPR in the carry-chain finalization.
- `mul64_hi_s` computes the unsigned high product and then conditionally
  subtracts the operands with guarded `IADD3`/`IADD3.X` using `-Rb`/`~Rb`
  modifiers. The sign predicates are produced by `ISETP` immediately before the
  guarded instructions, which is why guard latency is modeled separately.
- `mul64_lo` uses a fast path that writes `IMAD.WIDE.U32` directly into the
  destination pair when the destination does not overlap the operands.
- `sub64` uses `IADD3` with `-Rb` and `IADD3.X` with `~Rb`.

`EQUIX_SASS_MUL_DISABLE` can revert individual new multiply routines for
bisection:

| Bit | Meaning |
|---:|---|
| `1` | old `sub64` |
| `2` | old `mul64_lo` fast path |
| `4` | old `mul64_hi_u` |
| `8` | old `mul64_hi_s` |

## Diagnostic environment variables

All variables are optional. Defaults are the production settings.

### Feature gates

`EQUIX_SASS_DISABLE` is a bitmask; setting a bit replaces that optimization with
the older instruction sequence. Default `0` uses all optimizations.

| Bit | Mask | Meaning |
|---:|---:|---|
| 0 | `0x001` | `NOSCHED`: keep conservative default control words (no scheduler) |
| 1 | `0x002` | old branch-condition sequence |
| 2 | `0x004` | disable PRMT/in-place rotate fast paths |
| 3 | `0x008` | old SUB/SMULH/MUL64/UMULH sequences |
| 4 | `0x010` | old ADD_C/XOR_C immediate sequences |
| 5 | `0x020` | old prologue index/count/start forms |
| 6 | `0x040` | old final key-add sequences |
| 7 | `0x080` | old final output-address form |
| 8 | `0x100` | old SipHash constant-XOR sequences |
| 9 | `0x200` | omit `BSSY`/`BSYNC`/`BMOV` around branch loops |
| 10 | `0x400` | store a sentinel before HashX to trace stores |

Common diagnostic values:

- `510` (`0x1FE`): scheduler on, all instruction optimizations off.
- `511` (`0x1FF`): scheduler off, all instruction optimizations off. This is a
  diagnostic-only configuration and is not expected to be correct for the
  early-exit guard.
- `1023` (`0x3FF`): `511` plus no `BSSY`/`BSYNC`.
- `1535` (`0x5FF`): `511` plus early sentinel.

### Latency and gap overrides

| Variable | Default | Meaning |
|---|---:|---|
| `EQUIX_SASS_ALU_LAT` | 6 | normal ALU / immediate-move result latency |
| `EQUIX_SASS_MOVREG_LAT` | 10 | register-to-register `MOV` result latency |
| `EQUIX_SASS_WIDE_LAT` | 8 | `IMAD.WIDE.U32` result latency |
| `EQUIX_SASS_PRED_LAT` | 4 | predicate data / carry-input latency |
| `EQUIX_SASS_GUARD_LAT` | 12 | predicate used as an ALU guard |
| `EQUIX_SASS_BRANCH_LAT` | 14 | predicate used as a `BRA`/`EXIT` guard |
| `EQUIX_SASS_S2R_GAP` | 1 | minimum gap after `S2R` |
| `EQUIX_SASS_MIN_STALL` | 1 | global minimum stall floor (diagnostic) |
| `EQUIX_SASS_CTRL_GAP` | 0 | minimum gap for `STG`/`BRA`/`EXIT`/`BSSY`/`BSYNC`/`BMOV` |
| `EQUIX_SASS_NORMAL_GAP` | 0 | minimum gap for ordinary ALU/MOV instructions |
| `EQUIX_SASS_WAW` | 1 | enable WAW ordering; `0` disables it (diagnostic only) |
| `EQUIX_SASS_OP_LAT` | unset | per-opcode GPR result latency overrides |
| `EQUIX_SASS_MUL_DISABLE` | 0 | per-routine multiply reverts (table above) |

`EQUIX_SASS_OP_LAT` accepts comma-separated `opcode:latency` pairs, for example:

```bash
EQUIX_SASS_OP_LAT='0x202:10,0x225:8' ./bin/equix-solver bench --sass
```

The opcode is the low 12-bit instruction form (`0x202` = `MOV` reg, `0x225` =
`IMAD.WIDE` reg C, etc.); latency values are `1..30`.

Latency/gap overrides are for diagnosis. In particular,
`EQUIX_SASS_MIN_STALL=6` often hides missing dependencies by spacing every
instruction; it is useful to distinguish "some dependency is too short" from
"the instruction encoding is wrong", but it is not a production setting.

## Validation

The direct SASS kernel must be checked against Tor's CPU HashX, not just against
the C PTX emitter.

### CPU-only gate

```bash
make test
```

This builds and runs the Tor reference checks, the C PTX emitter check, the
ELF/CUBIN checks, and the CPU mirror test.

### SASS optimization sweep

With the scheduler on and all optimizations enabled by default:

```bash
for m in 510 508 506 502 494 478 446 382 254 0; do
  out=$(EQUIX_SASS_DISABLE=$m ./bin/equix-solver stream --count 1 \
        --prefetch 1 --sass --debug-hashes 2>&1)
  if echo "$out" | grep -q "mismatch\|invalid\|failed"; then
    echo "mask $m FAIL: $(echo "$out" | head -1)"
  else
    echo "mask $m OK"
  fi
done
```

The masks enable optimizations cumulatively:

- `510`: all old instruction sequences, scheduler on.
- `508`: new branch condition.
- `506`: + PRMT/in-place rotates.
- `502`: + new SUB/SMULH/MUL64/UMULH.
- `494`: + new ADD_C/XOR_C forms.
- `478`: + new prologue forms.
- `446`: + new final key-add.
- `382`: + new final output address.
- `254`: + new SipHash constant-XOR.
- `0`: all optimizations.

`--debug-hashes` copies the 65,536-entry GPU HashX table back and compares every
entry with Tor's CPU HashX before the reducer runs. A passing count-1 run
therefore checks 65,536 input values for one challenge; it is not a reducer-only
check.

For multiple challenges:

```bash
./bin/equix-solver stream --count 10 --prefetch 1 --sass --debug-hashes
```

Each challenge uses a distinct nonce and may produce a different HashX program,
so this exercises different instruction mixes and predicate patterns.

### Benchmarks

```bash
./bin/equix-solver bench --sass --repeats 5
./bin/equix-solver bench --repeats 5
```

`bench --sass` reports the direct-SASS hash kernel time; without `--sass` it
reports the PTX-JIT path. The reducer dominates the end-to-end `best_ms` on the
T4, so small differences in `hash_kernel_ms` do not necessarily change total
solve time.

### Last verified results

Verified on a Tesla T4 (SM75) with the scheduler fixes in commit `f4668c5`
(this documentation was added immediately afterward):

- `make test`: all CPU tests passed.
- Mask sweep `510, 508, 506, 502, 494, 478, 446, 382, 254, 0`: all `OK`.
- Default optimized kernel: 5 consecutive runs `OK`.
- `stream --count 10 --prefetch 1 --sass --debug-hashes`: all 10 challenges
  matched Tor's CPU HashX across all 65,536 inputs.
- `bench --sass --repeats 5`:
  - `hash_kernel_ms` around `0.1066 ms`;
  - `best_ms` around `365.3 ms`;
  - first-solution indices matched the PTX path.
- `bench --repeats 5` (PTX path):
  - `hash_kernel_ms` around `0.0410 ms`;
  - `best_ms` around `364.5 ms`.

The direct-SASS hash kernel is slower than the ptxas/PTX path on the T4, while
the end-to-end solve time is dominated by the reducer and is effectively the
same.

## Failure signatures and debugging checklist

- **All 65,536 entries wrong, `zero_gpu=0`, all slots written**
  - The HashX computation/store address is intact, but the hashes are wrong.
  - Check the scheduler latency model, WAW ordering, register-`MOV` latency,
    guard latency, and any changed `IADD3.X`/predicate encoding.
  - Useful bisection: compare `EQUIX_SASS_MIN_STALL=5` vs `6`; if floor 6 fixes
    it, a dependency or encoding assumption is too short. If floor 6 does not
    fix it, suspect instruction semantics (for example, a carry-out placed in
    the wrong predicate field).

- **Some entries are zero / missing**
  - Check the early-exit guard (`ISETP -> @P0 EXIT`) and branch/exit latency.
  - Disabling `BSSY`/`BSYNC` should not change the result; if it does, revisit
    the convergence sequence.

- **`CUDA_ERROR_ILLEGAL_INSTRUCTION` at a high register**
  - Check the `.nv.info` `REGCOUNT` and the highest referenced register.
    SM75 requires two unused registers of headroom above the highest touched
    register; this kernel uses `NUM_REGS = 48` with a maximum of `R39`.

- **A changed instruction form silently changes results only on GPU**
  - Verify its predicate/operand fields against `nvdisasm` and the SM75
    DocumentSASS definitions.
  - Do not trust a CPU interpreter that was updated from the same encoder
    assumptions; verify the field roles independently (for example, by
    cross-checking a ptxas-generated sequence with `addc.cc.u32` or by a
    dedicated GPU test).

- **Diagnostic-only configurations**
  - `EQUIX_SASS_DISABLE` with bit 0 set (`511`, `1023`, `1535`) disables the
    scheduler and uses conservative default control words. These modes are for
    bring-up/bisection, not normal operation.
  - Latency/gap overrides and `EQUIX_SASS_MUL_DISABLE` are also diagnostic.
    Default values are the production configuration.
