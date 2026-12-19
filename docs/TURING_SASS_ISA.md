# Turing (SM75) SASS ISA Reference

This is a practical, reverse-engineered reference for the SASS instruction set used by **Turing / Compute Capability 7.5** GPUs, including the Tesla T4 and the RTX 20-series parts. It is written for people who need to read, generate, patch, or validate SM75 machine code rather than CUDA C.

**Scope.** The document enumerates the complete SM75 instruction inventory used to build this repository:

- **184 instruction names**: the union of NVIDIA’s public Turing opcode table (163 names) and the SM75 Rosetta ISA description embedded in `nvdisasm` 12.4 (160 base opcodes; 21 are additional/internal names).

- **898 instruction classes/forms** in Appendix A. Each class is one concrete operand/modifier/encoding family; “class” here is nvdisasm’s term for a form.

- **94 special registers** in Appendix B.

- The extra internal names are included because “every SM75 instruction” is not the same set as “every instruction in the public table.” They are marked as internal/graphics/ray-tracing and should not be treated as portable CUDA instructions.

**Important:** SASS is not a stable public ABI. NVIDIA does not support hand-written SASS, and encodings, scheduling rules, and even instruction availability can differ between chips, drivers, and toolchain versions. This document targets the SM75 encoding family as exposed by the CUDA 12.4 toolchain; verify anything you generate with `nvdisasm` and on the target GPU.

**How the inventory was obtained.** The public opcode names and descriptions come from the Turing table in NVIDIA’s *CUDA Binary Utilities* (CUDA 12.8 documentation). The exact SM75 forms come from the Rosetta ISA description embedded in `nvdisasm` 12.4, extracted offline with the DocumentSASS technique. The Markdown is an original summary; it does not include the extracted Rosetta file itself.

## Contents

- [1. Execution model and instruction word](#1-execution-model-and-instruction-word)
- [2. Scheduling, scoreboards, and convergence](#2-scheduling-scoreboards-and-convergence)
- [3. How to read the instruction entries](#3-how-to-read-the-instruction-entries)
- [4. Instruction reference](#4-instruction-reference)
- [5. Worked SASS examples](#5-worked-sass-examples)
- [Appendix A. Complete SM75 instruction-class inventory](#appendix-a-complete-sm75-instruction-class-inventory)
- [Appendix B. Special registers](#appendix-b-special-registers)
- [Appendix C. Common modifier and compare vocabulary](#appendix-c-common-modifier-and-compare-vocabulary)
- [Appendix D. Writing and validating SM75 SASS](#appendix-d-writing-and-validating-sm75-sass)
- [Appendix E. Coverage and caveats](#appendix-e-coverage-and-caveats)

## 1. Execution model and instruction word

Turing executes 128-bit SASS instructions. A kernel image is a CUDA ELF (`EM_CUDA`, machine 190); `.text.<kernel>` contains the instruction stream, and `.nv.info`/`.nv.info.<kernel>` describe registers, parameters and exit offsets.

The common Volta/Turing-family instruction layout is:

| Bits | Field | Meaning |
|---:|---|---|
| 0–11 | opcode + form | Instruction opcode and operand-form bits. The exact split is instruction-dependent. |
| 12–14 | guard predicate | `P0`–`P6`; `7` means `PT` (always execute). |
| 15 | guard negation | Set for `@!Pn`. |
| 16–23 | `Rd` | Destination register (8 bits; `255` = `RZ`). |
| 24–31 | `Ra` | Source A / first source. |
| 32–39 | `Rb` | Source B / second source, or immediate depending on form. |
| 40–63 | extra immediate / form fields | Varies by instruction. |
| 64–71 | `Rc` | Third source / second destination register. |
| 72–104 | modifiers / immediates | Rounding, cache policy, memory scope, LUTs, predicate inputs/outputs, etc. |
| 105–108 | stall | Cycles to wait before issuing the next instruction. |
| 109 | yield | Allow the warp scheduler to switch warps. |
| 110–112 | write scoreboard | Scoreboard set by a variable-latency result (`7` = none). |
| 113–115 | read scoreboard | Scoreboard releasing source operands (`7` = none). |
| 116–121 | wait mask | Bitmask of scoreboards to wait for before issue. |
| 122–125 | reuse | Operand reuse-cache flags. |
| 126–127 | reserved/extension | Normally zero on SM75. |

The low 12 bits are the opcode/form field, but the boundary between “opcode” and “form” is not fixed across instruction families. The Rosetta `OPCODES`/`ENCODING` data gives the exact bit positions for each class. For hand-written code, the practical rule is: start from a known-good encoding of the class you need, change only the documented operand/modifier/control fields, and validate with `nvdisasm -hex`.

### Registers, predicates, and constant memory

- **GPRs:** `R0`–`R253` are ordinary GPRs in the SM75 class checks; `R254` is reserved and `R255` is `RZ`, which reads zero and discards writes. 64-bit operands occupy an aligned pair (`Rd:Rd+1`); 128-bit operands occupy four aligned registers. On SM75 the usable per-thread register count is limited by the kernel’s `.nv.info` `REGCOUNT` and the launch configuration. Leave two registers of headroom: ptxas-generated SM75 cubins always declare `REGCOUNT = highest_referenced_register + 3`, and touching the top two declared registers raises `CUDA_ERROR_ILLEGAL_INSTRUCTION` at the first such instruction even though `nvdisasm` accepts the instruction.

- **Uniform registers:** `UR0`–`UR62`, plus `URZ` (encoded as `63`). These are warp-uniform and are used by the `U*` instructions.

- **Predicates:** `P0`–`P6`, plus `PT` (encoded as `7`) for always-true. Uniform predicates are `UP0`–`UP6` and `UPT`.

- **Convergence barriers:** `B0`–`B15`. `BSSY`/`BSYNC`/`BMOV`/`B2R`/`R2B` manipulate these.

- **Constant memory:** `c[bank][offset]`. Bank 0 contains driver-populated kernel parameters and launch constants. The kernel-parameter base is usually `c[0x0][0x160]` for a simple kernel; the exact offsets are in `.nv.info.<kernel>` (`EIATTR_PARAM_CBANK`, `EIATTR_KPARAM_INFO`).

- **Special registers:** `SR_*`; read them with `S2R`/`CS2R`/`S2UR` and write selected ones with `SET*`/`R2*` instructions. Appendix B lists the names found in the SM75 specification.


### Predication and modifiers

Almost every instruction may be predicated with `@P0` or `@!P0`. If the guard is false, the instruction does not issue its write side effects (and for variable-latency operations does not set its scoreboard). Native branch/exit/convergence instructions use the guard too.


Modifier syntax is instruction-specific. The templates in this document use placeholders such as `[.FMZ]`, `[.Round1]`, `[.SCO]`, `[.COP]` and `[.SIZE3]`. These are **groups of allowed modifier values**, not literal spellings. Examples:

| Placeholder | Common values / meaning |
|---|---|
| `[.FMZ]` | `no-fmz`/`FMZ`/`FTZ` flush-to-zero modes |
| `[.Round1]` | `RN` (nearest), `RM` (minus/floor), `RP` (plus/ceil), `RZ` (toward zero) |
| `[.COP]` | Cache operation/eviction policy, e.g. `EN`, `EF`, `LU`, streaming hints |
| `[.SIZE3]` | Access size: `U8`, `S8`, `U16`, `S16`, `32`, `64`, `128` |
| `[.SCO]` | Memory scope: `CTA`, `GPU`, `SYS` |
| `[.SEM...]` | Memory semantics such as weak/strong/constant/MMIO |
| `[.FMT...]` | Integer/floating format or conversion mode |
| `[.SDIR]` | Shift direction left/right |
| `[.HILO]` | Select low or high 32-bit half of a funnel shift |
| `[.LUTOnly]`, `[.LOP_POP]` | LUT/predicate-population mode for `LOP3` |
| `[.BarArv]`, `[.BarRED]` | Barrier arrive/reduction mode |

`[-]` before a source means the operand can be negated; `[||]` means optional absolute-value/negate formatting in FP forms. `[!]P` means an optional negated predicate. The exact spellings are shown by `nvdisasm` for the specific class; Appendix A records the operand template for every class.

## 2. Scheduling, scoreboards, and convergence

SM75 has a fixed-latency ALU pipeline and a variable-latency memory/special path. The 128-bit control word is part of the instruction, not separate metadata:

For the repository-specific scheduler and `IADD3.X` predicate/carry model, see
[SASS_SCHEDULER.md](SASS_SCHEDULER.md).

- **Fixed-latency ALU instructions** (integer/FP arithmetic, logic, shifts, compares) use the stall field. A producer should stall enough cycles for its result to be readable. On SM75, ptxas commonly uses stalls of 1–6 for ALU ops, up to about 8 for wide multiply/accumulate, and up to 15 for long fixed-latency operations.

- **Variable-latency instructions** (`LDG/LDS/LDL`, `S2R`, `MUFU`, conversions, some texture/surface operations) set a **write scoreboard** (`0..6`) and a later consumer waits on the matching bit in its **wait mask**. The read scoreboard releases source registers for reuse; ptxas also uses it for stores and long-latency consumers.

- **Stall + yield validity:** not every combination of stall and yield is accepted by the opex tables. For example, very high stalls with yield set can be invalid for some classes. When hand-writing, use a conservative, verified control word; using stall=11 with yield=1 is generally accepted for the common ALU/control classes used in this repo, but `nvdisasm` is the authority for the exact instruction class.

- **Convergence:** Turing uses compiler-managed convergence barriers. A divergent branch should normally be enclosed by `BSSY Bn, target` and a matching `BSYNC Bn`; the target is the instruction after the `BSYNC`. Ptxas typically emits one region per branch, with `BMOV.32.CLEAR RZ, Bn` before `BSSY`. A single global region around many branches can produce a long-lived divergence state and is not recommended.

- **Branch offsets:** `BRA`, `BSSY` and `CALL` immediates are relative to the next instruction PC (the instruction after the one containing the offset). `nvdisasm` resolves them to labels.

- **Control-flow rule of thumb:** if one thread in a warp can execute a different path, include convergence management; if all threads in a warp take the same path, a uniform branch (or standard predication) is cheaper.

## 3. How to read the instruction entries

Each entry below gives the mnemonic, its meaning, a short usage note, and the number of SM75 forms. The **form templates** are shown for the first few classes. Appendix A lists every one of the 898 classes with its complete operand template.

Form operands use the names from the Rosetta description: `Rd`, `Ra`, `Rb`, `Rc` are GPRs; `URb`/`URc` are uniform registers; `Pu`/`Pv`/`Pp` are predicates; `Sb`/`Sc` are immediates; `c[bank][addr]` is a constant-memory word; `[.X]` is a modifier group; `[-]`/`[||]` are optional sign/abs modifiers. A class name such as `iadd3_noimm__RRR_RRR` encodes the operand family (`R`=register, `C`=constant, `UR`=uniform, `I`=immediate) and the specific modifier variant.

## 4. Instruction reference

### Floating-Point and Tensor-Core Instructions

#### `FADD`

**Description:** FP32 Add.

**Use:** Adds two FP32 values. The third operand may be a register, an immediate, a constant-bank word, or a uniform register depending on the form. Supports `.RN/.RM/.RP/.RZ` rounding, `.FMZ`/`.FTZ`, `.SAT`, and operand negation/absolute-value modifiers.

**Form examples:**

```text
@[!]P FADD [.FTZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] c[bank][addr]
@[!]P FADD [.FTZ] [.Round1] [.SAT] Rd , [-] [||] Ra , Sc
@[!]P FADD [.FTZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] Rc
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `FADD32I`

**Description:** FP32 Add.

**SM75 status:** Immediate form / compatibility spelling of `FADD`.

**Use:** Immediate-form spelling of FP32 add. Prefer the immediate form of `FADD` when writing SM75 SASS.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `FCHK`

**Description:** Floating-point Range Check.

**Use:** Checks an FP32 input for NaN/Inf/out-of-range before a conversion or arithmetic sequence. Compilers use it to preserve IEEE exception behavior; it is not a normal arithmetic instruction.

**Form examples:**

```text
@[!]P FCHK [.ChkMode] Pu , [-] [||] Ra , [-] [||] c[bank][addr]
@[!]P FCHK [.ChkMode] Pu , [-] [||] Ra , Sb
@[!]P FCHK [.ChkMode] Pu , [-] [||] Ra , [-] [||] Rb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `FFMA`

**Description:** FP32 Fused Multiply and Add.

**Use:** Fused multiply-add `Rd = Ra * Rb + Rc` in FP32, with a single rounding step. Supports rounding, `.FMZ`/`.FTZ`, `.SAT`, and source negation/absolute-value modifiers.

**Form examples:**

```text
@[!]P FFMA [.FMZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] c[bank][addr] , [-] [||] Rc
@[!]P FFMA [.FMZ] [.Round1] [.SAT] Rd , [-] [||] Ra , Sb , [-] [||] Rc
@[!]P FFMA [.FMZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] Rb , [-] [||] c[bank][addr]
```
**SM75 forms:** 9 class(es); see Appendix A for all operand templates.

#### `FFMA32I`

**Description:** FP32 Fused Multiply and Add.

**SM75 status:** Immediate form / compatibility spelling of `FFMA`.

**Use:** Immediate-form spelling of FP32 FMA; use `FFMA` with an immediate operand on SM75.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `FMNMX`

**Description:** FP32 Minimum/Maximum.

**Use:** FP32 minimum/maximum. A predicate operand chooses min or max; use it for ordered floating-point selection without a branch.

**Form examples:**

```text
@[!]P FMNMX [.FTZ] Rd , [-] [||] Ra , [-] [||] c[bank][addr] , [!]Pp
@[!]P FMNMX [.FTZ] Rd , [-] [||] Ra , Sb , [!]Pp
@[!]P FMNMX [.FTZ] Rd , [-] [||] Ra , [-] [||] Rb , [!]Pp
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `FMUL`

**Description:** FP32 Multiply.

**Use:** Multiplies two FP32 values. Supports the same rounding, FTZ/FMZ and saturation modifiers as `FADD`/`FFMA`.

**Form examples:**

```text
@[!]P FMUL [.FMZ] [.Scale] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] c[bank][addr]
@[!]P FMUL [.FMZ] [.Scale] [.Round1] [.SAT] Rd , [-] [||] Ra , Sb
@[!]P FMUL [.FMZ] [.Scale] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] Rb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `FMUL32I`

**Description:** FP32 Multiply.

**SM75 status:** Immediate form / compatibility spelling of `FMUL`.

**Use:** Immediate-form spelling of FP32 multiply; use `FMUL` with an immediate operand on SM75.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `FSEL`

**Description:** Floating Point Select.

**Use:** Selects one of two FP32 source values under a predicate. The predicate is a normal source operand; it is useful for branchless blends.

**Form examples:**

```text
@[!]P FSEL [.FTZ] Rd , [-] [||] Ra , [-] [||] c[bank][addr] , [!]Pp
@[!]P FSEL [.FTZ] Rd , [-] [||] Ra , Sb , [!]Pp
@[!]P FSEL [.FTZ] Rd , [-] [||] Ra , [-] [||] Rb , [!]Pp
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `FSET`

**Description:** FP32 Compare And Set.

**Use:** Floating-point compare that writes a register result rather than predicates. It can produce ordered/unordered comparison masks and is used for branchless comparisons.

**Form examples:**

```text
@[!]P FSET [.BFONLY] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra , [-] [||] c[bank][addr] , [!]Pp
@[!]P FSET [.BFONLY] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra , Sb , [!]Pp
@[!]P FSET [.BFONLY] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra , [-] [||] Rb , [!]Pp
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `FSETP`

**Description:** FP32 Compare And Set Predicate.

**Use:** Floating-point compare that writes one or two predicate registers. Use comparison condition and boolean-combiner modifiers (`.AND/.OR/.XOR`) to combine with an incoming predicate.

**Form examples:**

```text
@[!]P FSETP [.FCMP] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra , [-] [||] c[bank][addr] , [!]Pp
@[!]P FSETP [.FCMP] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra , Sb , [!]Pp
@[!]P FSETP [.FCMP] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra , [-] [||] Rb , [!]Pp
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `FSWZADD`

**Description:** FP32 Swizzle Add.

**Use:** FP32 swizzle-add shader instruction. It is intended for graphics/pixel swizzle arithmetic; most compute kernels do not need it.

**Form examples:**

```text
@[!]P FSWZADD [.FTZ] [.Round1] [.NDV] Rd , Ra , Rc , NP:npCtrl
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `MUFU`

**Description:** FP32 Multi Function Operation.

**Use:** Multi-function unit operation: `.RCP`, `.RSQ`, `.EX2`, `.LG2`, `.SIN`, `.COS`, `.SQRT` (and FP16 forms on Turing). MUFU is variable-latency; ptxas normally assigns a write scoreboard for its result.

**Form examples:**

```text
@[!]P MUFU [.MUFU_OP] Rd , [-] [||] c[bank][addr]
@[!]P MUFU [.MUFU_OP] Rd , Sb
@[!]P MUFU [.MUFU_OP] Rd , [-] [||] Rb
```
**SM75 forms:** 10 class(es); see Appendix A for all operand templates.

#### `HADD2`

**Description:** FP16 Add.

**Use:** Packed FP16x2 add. Both halves are added independently; the syntax normally names a 32-bit destination/source pair holding two FP16 values.

**Form examples:**

```text
@[!]P HADD2 [.OFMT] [.FTZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ]
@[!]P HADD2 [.OFMT] [.FTZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , Sc , Sc1
@[!]P HADD2 [.OFMT] [.FTZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] Rc [.ISWZ]
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `HADD2_32I`

**Description:** FP16 Add.

**SM75 status:** Immediate form / compatibility spelling of `HADD2`.

**Use:** Immediate-form compatibility spelling of `HADD2`.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `HFMA2`

**Description:** FP16 Fused Mutiply Add.

**Use:** Packed FP16x2 fused multiply-add; each half is fused independently.

**Form examples:**

```text
@[!]P HFMA2 [.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ] , [-] [||] Rc [.ISWZ]
@[!]P HFMA2 [.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , Sb , Sb1 , [-] [||] Rc [.ISWZ]
@[!]P HFMA2 [.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] Rb [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ]
```
**SM75 forms:** 9 class(es); see Appendix A for all operand templates.

#### `HFMA2_32I`

**Description:** FP16 Fused Mutiply Add.

**SM75 status:** Immediate form / compatibility spelling of `HFMA2`.

**Use:** Immediate-form compatibility spelling of `HFMA2`.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `HMMA`

**Description:** Matrix Multiply and Accumulate.

**Use:** Tensor-core matrix multiply-accumulate. Turing forms perform 16x8x8-style matrix products with FP16 inputs and FP16/FP32 accumulation; the destination is a register group and operands are register/constant groups.

**Form examples:**

```text
@[!]P HMMA [.ONLY884] [.F16ONLY_hmma] [.F16ONLY_hmma] [.STEP_STEP0_STEP1] [.SATFINITE] Rd , [-] Ra [.TNSPA] , [-] Rb [.TNSPA] , Rc
@[!]P HMMA [.ONLY884] [.F32ONLY_hmma] [.FloatNo64] [.STEPS] [.SATFINITE] Rd , [-] Ra [.TNSPA] , [-] Rb [.TNSPA] , Rc
@[!]P HMMA [.SIZE_HMMA_X8] [.FloatNo64] [.ALTFMT] [.SATFINITE] Rd , [-] Ra , [-] Rb , Rc
```
**SM75 forms:** 3 class(es); see Appendix A for all operand templates.

#### `HMUL2`

**Description:** FP16 Multiply.

**Use:** Packed FP16x2 multiply; both halves are multiplied independently.

**Form examples:**

```text
@[!]P HMUL2 [.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ]
@[!]P HMUL2 [.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , Sb , Sb1
@[!]P HMUL2 [.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] Rb [.ISWZ]
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `HMUL2_32I`

**Description:** FP16 Multiply.

**SM75 status:** Immediate form / compatibility spelling of `HMUL2`.

**Use:** Immediate-form compatibility spelling of `HMUL2`.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `HSET2`

**Description:** FP16 Compare And Set.

**Use:** Packed FP16x2 compare that writes packed compare-result values to a register.

**Form examples:**

```text
@[!]P HSET2 [.BVal] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ] , [!]Pp
@[!]P HSET2 [.BVal] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra [.ISWZ] , Sc , Sc1 , [!]Pp
@[!]P HSET2 [.BVal] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra [.ISWZ] , [-] [||] Rc [.ISWZ] , [!]Pp
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `HSETP2`

**Description:** FP16 Compare And Set Predicate.

**Use:** Packed FP16x2 compare that writes predicates. Use it for branchless half2 comparisons.

**Form examples:**

```text
@[!]P HSETP2 [.FCMP] [.H_AND] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ] , [!]Pp
@[!]P HSETP2 [.FCMP] [.H_AND] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra [.ISWZ] , Sc , Sc1 , [!]Pp
@[!]P HSETP2 [.FCMP] [.H_AND] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra [.ISWZ] , [-] [||] Rc [.ISWZ] , [!]Pp
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `DADD`

**Description:** FP64 Add.

**Use:** FP64 add. FP64 throughput on Turing consumer/T4 parts is much lower than FP32; use only when double precision is required.

**Form examples:**

```text
@[!]P DADD [.Round1] Rd , [-] [||] Ra , [-] [||] c[bank][addr]
@[!]P DADD [.Round1] Rd , [-] [||] Ra , [-] [||] Rc
@[!]P DADD [.Round1] Rd , [-] [||] Ra , [-] [||] URc
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `DFMA`

**Description:** FP64 Fused Mutiply Add.

**Use:** FP64 fused multiply-add, with one rounding step.

**Form examples:**

```text
@[!]P DFMA [.Round1] Rd , [-] [||] Ra , [-] [||] c[bank][addr] , [-] [||] Rc
@[!]P DFMA [.Round1] Rd , [-] [||] Ra , [-] [||] Rb , [-] [||] c[bank][addr]
@[!]P DFMA [.Round1] Rd , [-] [||] Ra , [-] [||] Rb , [-] [||] Rc
```
**SM75 forms:** 9 class(es); see Appendix A for all operand templates.

#### `DMUL`

**Description:** FP64 Multiply.

**Use:** FP64 multiply.

**Form examples:**

```text
@[!]P DMUL [.Round1] Rd , [-] [||] Ra , [-] [||] c[bank][addr]
@[!]P DMUL [.Round1] Rd , [-] [||] Ra , [-] [||] Rb
@[!]P DMUL [.Round1] Rd , [-] [||] Ra , [-] [||] URb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `DSETP`

**Description:** FP64 Compare And Set Predicate.

**Use:** FP64 compare that writes predicates; same comparison/combiner rules as `FSETP`/`ISETP`.

**Form examples:**

```text
@[!]P DSETP [.DSETP_FCMP] [.Bop] Pu , Pv , [-] [||] Ra , [-] [||] c[bank][addr] , [!]Pp
@[!]P DSETP [.DSETP_FCMP] [.Bop] Pu , Pv , [-] [||] Ra , [-] [||] Rc , [!]Pp
@[!]P DSETP [.DSETP_FCMP] [.Bop] Pu , Pv , [-] [||] Ra , [-] [||] URc , [!]Pp
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

### Integer, Bit, and Tensor-Core Instructions

#### `BMMA`

**Description:** Bit Matrix Multiply and Accumulate.

**Use:** Bit-matrix multiply-accumulate for binary tensor-core workloads. Operands are register groups; the form on SM75 is the `88128` bit-matrix shape.

**Form examples:**

```text
@[!]P BMMA [.ONLY88128] [.XORONLY] [.POPCONLY] Rd , Ra [.ROWONLY] , Rb [.COLONLY] , Rc
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `BMSK`

**Description:** Bitfield Mask.

**Use:** Builds a bitfield mask or applies a bitfield window. Compilers use it for field insertion/extraction and alignment masks.

**Form examples:**

```text
@[!]P BMSK [.CWMode] Rd , Ra , c[bank][addr]
@[!]P BMSK [.CWMode] Rd , Ra , Rb
@[!]P BMSK [.CWMode] Rd , Ra , URb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `BREV`

**Description:** Bit Reverse.

**Use:** Bit-reverses a 32-bit integer. Useful for bit-reversal addressing and bit-manipulation kernels.

**Form examples:**

```text
@[!]P BREV Rd , c[bank][addr]
@[!]P BREV Rd , Rb
@[!]P BREV Rd , URb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `FLO`

**Description:** Find Leading One.

**Use:** Finds the leading one bit of an integer (highest set-bit index), with defined results for zero. Used for clz/bit-length style algorithms.

**Form examples:**

```text
@[!]P FLO [.FMT] [.SH] Rd , Pu , [~] c[bank][addr]
@[!]P FLO [.FMT] [.SH] Rd , Pu , [~] Rb
@[!]P FLO [.FMT] [.SH] Rd , Pu , [~] URb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `IABS`

**Description:** Integer Absolute Value.

**Use:** Integer absolute value. The source may be register, constant, uniform or immediate; destination is a 32-bit GPR.

**Form examples:**

```text
@[!]P IABS Rd , c[bank][addr]
@[!]P IABS Rd , Rb
@[!]P IABS Rd , URb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `IADD`

**Description:** Integer Addition.

**SM75 status:** Legacy two-operand integer add; SM75 normally encodes `IADD3`.

**Use:** Legacy integer add mnemonic. On SM75 the native three-input form is `IADD3`; use `IADD3` unless reproducing older SASS.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `IADD3`

**Description:** 3-input Integer Addition.

**Use:** Three-input 32-bit integer add `Rd = Ra + Rb + Rc`. The form with carry outputs writes carry predicates; `IADD3.X` consumes a carry-in and is the standard high-word instruction for 64-bit adds. Operands can be registers, constants, uniform registers or one immediate.

**Form examples:**

```text
@[!]P IADD3 Rd , Pu , Pv , [-] Ra , Sb , [-] Rc
@[!]P IADD3 Rd , Pu , Pv , [-] Ra , [-] c[bank][addr] , [-] Rc
@[!]P IADD3 Rd , Pu , Pv , [-] Ra , [-] Rb , [-] Rc
```
**SM75 forms:** 10 class(es); see Appendix A for all operand templates.

#### `IADD32I`

**Description:** Integer Addition.

**SM75 status:** Immediate form of `IADD3`.

**Use:** Immediate-form compatibility spelling of `IADD3`.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `IDP`

**Description:** Integer Dot Product and Accumulate.

**Use:** Integer dot product and accumulate. The `2A`/`4A` forms multiply packed 16-bit or 8-bit elements and add the products into a 32-bit accumulator.

**Form examples:**

```text
@[!]P IDP [.MODE_2ALO_2AHI] [.SRCFMT16A] [.SRCFMT_U8_S8] Rd , Ra , c[bank][addr] , [-] Rc
@[!]P IDP [.MODE_2ALO_2AHI] [.SRCFMT16A] [.SRCFMT_U8_S8] Rd , Ra , Rb , [-] Rc
@[!]P IDP [.MODE_2ALO_2AHI] [.SRCFMT16A] [.SRCFMT_U8_S8] Rd , Ra , URb , [-] Rc
```
**SM75 forms:** 8 class(es); see Appendix A for all operand templates.

#### `IDP4A`

**Description:** Integer Dot Product and Accumulate.

**SM75 status:** Four-element byte dot-product form of `IDP`.

**Use:** Four-element byte dot-product form of `IDP`; use the `4A` form of `IDP` on SM75.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `IMAD`

**Description:** Integer Multiply And Add.

**Use:** Integer multiply-add `Rd = Ra * Rb + Rc`. The wide form (`IMAD.WIDE.U32`) produces a 64-bit result from 32-bit operands and is the main instruction for 32x32->64 products; `.X` forms consume a carry predicate. `IMAD.MOV` is the common register-move encoding emitted by ptxas.

**Form examples:**

```text
@[!]P IMAD [.LOOnly] [.FMT] Rd , Ra , c[bank][addr] , [-] Rc
@[!]P IMAD [.LOOnly] [.FMT] Rd , Ra , Rb , [-] c[bank][addr]
@[!]P IMAD [.LOOnly] [.FMT] Rd , Ra , Rb , [-] Rc
```
**SM75 forms:** 50 class(es); see Appendix A for all operand templates.

#### `IMMA`

**Description:** Integer Matrix Multiply and Accumulate.

**Use:** Integer matrix multiply-accumulate for int8/int4 tensor-core workloads; shapes include `8816` and `8832`.

**Form examples:**

```text
@[!]P IMMA [.ONLY8816] [.SRCFMT_U8_S8] [.SRCFMT_U8_S8] [.SAT] Rd , Ra [.ROWONLY] , Rb [.COLONLY] , Rc
@[!]P IMMA [.ONLY8832] [.SRCFMTA_U4_S4] [.SRCFMTA_U4_S4] [.SAT] Rd , Ra [.ROWONLY] , Rb [.COLONLY] , Rc
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `IMNMX`

**Description:** Integer Minimum/Maximum.

**Use:** Integer minimum/maximum. A predicate selects min or max; use it for branchless integer clamping.

**Form examples:**

```text
@[!]P IMNMX [.FMT] Rd , Ra , c[bank][addr] , [!]Pp
@[!]P IMNMX [.FMT] Rd , Ra , Rb , [!]Pp
@[!]P IMNMX [.FMT] Rd , Ra , URb , [!]Pp
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `IMUL`

**Description:** Integer Multiply.

**SM75 status:** Legacy integer multiply; SM75 normally encodes `IMAD` with `RZ`.

**Use:** Legacy integer multiply; SM75 normally uses `IMAD` with `RZ` as the addend.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `IMUL32I`

**Description:** Integer Multiply.

**SM75 status:** Immediate integer multiply form.

**Use:** Immediate integer multiply form; use `IMAD` with an immediate.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `ISCADD`

**Description:** Scaled Integer Addition.

**SM75 status:** Scaled integer add; SM75 normally encodes `LEA`.

**Use:** Scaled integer add `Ra + (Rb << scale)`. On SM75 this is normally encoded as `LEA`.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `ISCADD32I`

**Description:** Scaled Integer Addition.

**SM75 status:** Immediate scaled integer add; use `LEA`.

**Use:** Immediate scaled integer add; use `LEA` with an immediate.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `ISETP`

**Description:** Integer Compare And Set Predicate.

**Use:** Integer compare that writes one or two predicate registers. Comparison condition and boolean combiner (`.AND/.OR/.XOR`) are modifiers; the source may be register, constant, uniform register or immediate.

**Form examples:**

```text
@[!]P ISETP [.ICmpAll] [.FMT] [.Bop] [.EX] Pu , Pv , Ra , c[bank][addr] , [!]Pp , [!]Pr
@[!]P ISETP [.ICmpAll] [.FMT] [.Bop] [.EX] Pu , Pv , Ra , Rb , [!]Pp , [!]Pr
@[!]P ISETP [.ICmpAll] [.FMT] [.Bop] [.EX] Pu , Pv , Ra , URb , [!]Pp , [!]Pr
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `LEA`

**Description:** LOAD Effective Address.

**Use:** Load-effective-address style integer add: `Rd = base + (offset << scale)`. `.HI`/`.X` variants compute high words and carry chains for 64-bit address arithmetic.

**Form examples:**

```text
@[!]P LEA [.HIONLY_lea] Rd , Pu , [-] Ra , Rb , Sc , scaleU5
@[!]P LEA [.HIONLY_lea] Rd , Pu , [-] Ra , Sb , Rc , scaleU5
@[!]P LEA [.HIONLY_lea] [.SX32ONLY] Rd , Pu , [-] Ra , Sb , scaleU5
```
**SM75 forms:** 32 class(es); see Appendix A for all operand templates.

#### `LOP`

**Description:** Logic Operation.

**SM75 status:** Legacy logic operation; SM75 normally encodes `LOP3`.

**Use:** Legacy logic mnemonic. SM75 normally encodes three-input logic as `LOP3`.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `LOP3`

**Description:** Logic Operation.

**Use:** Arbitrary three-input bitwise operation selected by an 8-bit LUT. For inputs A, B, C the LUT bit index is `(A << 2) | (B << 1) | C`; common LUTs are `0x3c` XOR, `0xc0` AND, `0xfc` OR, `0x0f` NOT. It can also write a predicate result.

**Form examples:**

```text
@[!]P LOP3 [.LUTOnly] [.LOP_POP] Pu , Rd , Ra , c[bank][addr] , Rc , imm8 , [!]Pp
@[!]P LOP3 [.LUTOnly] [.LOP_POP] Pu , Rd , Ra , Rb , Rc , imm8 , [!]Pp
@[!]P LOP3 [.LUTOnly] [.LOP_POP] Pu , Rd , Ra , URb , Rc , imm8 , [!]Pp
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `LOP32I`

**Description:** Logic Operation.

**SM75 status:** Immediate logic operation; use `LOP3`.

**Use:** Immediate/2-input compatibility form of `LOP3`.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `POPC`

**Description:** Population count.

**Use:** Counts set bits in a 32-bit word (population count).

**Form examples:**

```text
@[!]P POPC Rd , [~] c[bank][addr]
@[!]P POPC Rd , [~] Rb
@[!]P POPC Rd , [~] URb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `SHF`

**Description:** Funnel Shift.

**Use:** Funnel shift of a 64-bit value formed from two 32-bit source registers. Select left/right with `.L/.R`, signed/unsigned and 32/64-bit modes, and `.HI` to select the high 32-bit result. It is the core instruction for 64-bit shifts and rotates.

**Form examples:**

```text
@[!]P SHF [.SDIR] [.CWMode] [.FMT_shf] [.HILO] Rd , Ra , c[bank][addr] , Rc
@[!]P SHF [.SDIR] [.CWMode] [.FMT_shf] [.HILO] Rd , Ra , Rb , c[bank][addr]
@[!]P SHF [.SDIR] [.CWMode] [.FMT_shf] [.HILO] Rd , Ra , Rb , Rc
```
**SM75 forms:** 9 class(es); see Appendix A for all operand templates.

#### `SHL`

**Description:** Shift Left.

**SM75 status:** Legacy shift-left spelling; SM75 uses `SHF`/`IMAD.SHL`.

**Use:** Legacy shift-left spelling. On SM75 use `SHF` (or `IMAD.SHL` for certain constant shifts).

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `SHR`

**Description:** Shift Right.

**SM75 status:** Legacy shift-right spelling; SM75 uses `SHF`.

**Use:** Legacy shift-right spelling. On SM75 use `SHF`.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `VABSDIFF`

**Description:** Absolute Difference.

**Use:** Absolute difference of two unsigned 32-bit integers.

**Form examples:**

```text
@[!]P VABSDIFF [.FMT] Rd , Pu , Ra , c[bank][addr] , Rc
@[!]P VABSDIFF [.FMT] Rd , Pu , Ra , Rb , c[bank][addr]
@[!]P VABSDIFF [.FMT] Rd , Pu , Ra , Rb , Rc
```
**SM75 forms:** 9 class(es); see Appendix A for all operand templates.

#### `VABSDIFF4`

**Description:** Absolute Difference.

**Use:** Absolute difference of four packed byte pairs, producing packed byte results.

**Form examples:**

```text
@[!]P VABSDIFF4 [.SRCFMT_U8_S8] [.VRed2] Rd , Pu , Ra , c[bank][addr] , Rc
@[!]P VABSDIFF4 [.SRCFMT_U8_S8] [.VRed2] Rd , Pu , Ra , Rb , c[bank][addr]
@[!]P VABSDIFF4 [.SRCFMT_U8_S8] [.VRed2] Rd , Pu , Ra , Rb , Rc
```
**SM75 forms:** 9 class(es); see Appendix A for all operand templates.

### Conversion Instructions

#### `F2F`

**Description:** Floating Point To Floating Point Conversion.

**Use:** Converts between floating-point formats and precisions (for example FP32/FP16/FP64) with rounding and FTZ modifiers. Destination width determines the target format in the form.

**Form examples:**

```text
@[!]P F2F [.FTZ] [.DSTFMT_SRCFMT_F16F32_E8M7F32_BF16F32].srcfmt [.Round1] Rd , [-] [||] c[bank][addr]
@[!]P F2F [.FTZ] [.DSTFMT_SRCFMT_F16F32_E8M7F32_BF16F32].srcfmt [.Round1] Rd , Sb
@[!]P F2F [.FTZ] [.DSTFMT_SRCFMT_F16F32_E8M7F32_BF16F32].srcfmt [.Round1] Rd , [-] [||] Rb
```
**SM75 forms:** 25 class(es); see Appendix A for all operand templates.

#### `F2FP`

**Description:** Floating-point convert-and-pack (for example two F32 values into an F16x2 register)..

**Use:** Converts and packs floating-point values, commonly two FP32 values into one FP16x2 register. It is a register-packing conversion rather than a simple scalar convert.

**Form examples:**

```text
@[!]P F2FP [.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.PACK_ABONLY] [.RNDMODE_RN_RZ] Rd , Ra , c[bank][addr]
@[!]P F2FP [.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.PACK_ABONLY] [.RNDMODE_RN_RZ] Rd , Ra , Sb
@[!]P F2FP [.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.PACK_ABONLY] [.RNDMODE_RN_RZ] Rd , Ra , Rb
```
**SM75 forms:** 23 class(es); see Appendix A for all operand templates.

#### `F2I`

**Description:** Floating Point To Integer Conversion.

**Use:** Converts floating-point to integer. Signed/unsigned, destination width and rounding mode are encoded in the class; destination can be a 64-bit register pair for wide forms.

**Form examples:**

```text
@[!]P F2I [.FTZ] [.DSTFMT_U64_S64] [.Float16] [.Round3] [.NTZ] Rd , [-] [||] c[bank][addr] [.HSEL]
@[!]P F2I [.FTZ] [.DSTFMT_U64_S64] [.Float32] [.Round3] [.NTZ] Rd , [-] [||] c[bank][addr]
@[!]P F2I [.FTZ] [.DSTFMT_U64_S64] [.Float64] [.Round3] [.NTZ] Rd , [-] [||] c[bank][addr]
```
**SM75 forms:** 30 class(es); see Appendix A for all operand templates.

#### `I2F`

**Description:** Integer To Floating Point Conversion.

**Use:** Converts integer to floating-point. Source width/signedness and destination precision are encoded in the form.

**Form examples:**

```text
@[!]P I2F [.Float64] [.SRCFMT_U16_S16] [.Round1] Rd , c[bank][addr] [.HSEL]
@[!]P I2F [.Float64] [.SRCFMT_U32_S32] [.Round1] Rd , c[bank][addr]
@[!]P I2F [.Float64] [.DSTFMT_U64_S64] [.Round1] Rd , c[bank][addr]
```
**SM75 forms:** 40 class(es); see Appendix A for all operand templates.

#### `I2I`

**Description:** Integer To Integer Conversion.

**Use:** Integer-to-integer conversion (narrowing, widening, sign/zero extension, saturation).

**Form examples:**

```text
@[!]P I2I [.DSTFMT_i2i] [.S32ONLY_i2i] [.SATONLY] Rd , c[bank][addr]
@[!]P I2I [.DSTFMT_i2i] [.S32ONLY_i2i] [.SATONLY] Rd , Rb
@[!]P I2I [.DSTFMT_i2i] [.S32ONLY_i2i] [.SATONLY] Rd , URb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `I2IP`

**Description:** Integer To Integer Conversion and Packing.

**Use:** Integer convert-and-pack: converts two integer values and packs them into one register/half-register destination.

**Form examples:**

```text
@[!]P I2IP [.DSTFMT_S4_U4] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , c[bank][addr] , Rc [.ONLY24]
@[!]P I2IP [.DSTFMT_S4_U4] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , Rb , Rc [.ONLY24]
@[!]P I2IP [.DSTFMT_S4_U4] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , URb , Rc [.ONLY24]
```
**SM75 forms:** 15 class(es); see Appendix A for all operand templates.

#### `FRND`

**Description:** Round To Integer.

**Use:** Rounds a floating-point value to an integer-valued floating-point result using a rounding modifier. It does not by itself produce an integer register; use `F2I` for that.

**Form examples:**

```text
@[!]P FRND [.FTZ] [.F16ONLY] [.Round3] Rd , [-] [||] c[bank][addr] [.HSEL]
@[!]P FRND [.FTZ] [.F16ONLY] [.Round3] Rd , Sb
@[!]P FRND [.FTZ] [.F16ONLY] [.Round3] Rd , [-] [||] Rb [.HSEL]
```
**SM75 forms:** 15 class(es); see Appendix A for all operand templates.

### Movement and Warp-Data Instructions

#### `MOV`

**Description:** Move.

**Use:** Move a register, 32-bit immediate, or constant-bank word. The immediate and constant forms are the standard way to load a scalar into a GPR.

**Form examples:**

```text
@[!]P MOV Rd , c[bank][addr] , PixMaskU04
@[!]P MOV Rd , Sb , PixMaskU04
@[!]P MOV Rd , Rb , PixMaskU04
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `MOV32I`

**Description:** Move.

**SM75 status:** Immediate move; use the immediate form of `MOV`.

**Use:** Immediate move compatibility spelling; use the immediate form of `MOV`.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `MOVM`

**Description:** Move Matrix with Transposition or Expansion.

**Use:** Matrix move with optional transpose/expansion. It is used to prepare matrix/tensor operands and is not a general scalar move.

**Form examples:**

```text
@[!]P MOVM [.LDSM_SZ] [.MOVM_MODE] Rd , Ra
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `PRMT`

**Description:** Permute Register Pair.

**Use:** Byte permute of two 32-bit source registers. The selector chooses bytes from the 8-byte concatenation; use it for byte extraction, insertion and endian conversion.

**Form examples:**

```text
@[!]P PRMT [.PMode] Rd , Ra , c[bank][addr] , Rc
@[!]P PRMT [.PMode] Rd , Ra , Rb , c[bank][addr]
@[!]P PRMT [.PMode] Rd , Ra , Rb , Rc
```
**SM75 forms:** 9 class(es); see Appendix A for all operand templates.

#### `SEL`

**Description:** Select Source with Predicate.

**Use:** Selects one of two source values under a predicate; both sources may be registers, constants, uniform registers or immediates. It is the branchless scalar select.

**Form examples:**

```text
@[!]P SEL Rd , Ra , c[bank][addr] , [!]Pp
@[!]P SEL Rd , Ra , Rb , [!]Pp
@[!]P SEL Rd , Ra , URb , [!]Pp
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `SGXT`

**Description:** Sign Extend.

**Use:** Sign-extends a selected bitfield/width from a source register. Useful for narrow signed values and packed fields.

**Form examples:**

```text
@[!]P SGXT [.CWMode] [.FMT] Rd , Ra , c[bank][addr]
@[!]P SGXT [.CWMode] [.FMT] Rd , Ra , Rb
@[!]P SGXT [.CWMode] [.FMT] Rd , Ra , URb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `SHFL`

**Description:** Warp Wide Register Shuffle.

**Use:** Warp-wide register shuffle. The mode selects index, up, down or butterfly shuffle, with a lane mask and clamp; destination is a GPR and the instruction reads the warp's active lanes.

**Form examples:**

```text
@[!]P SHFL [.Shflmd] Pu , Rd , Ra , Sb , Sc
@[!]P SHFL [.Shflmd] Pu , Rd , Ra , Sb , Rc
@[!]P SHFL [.Shflmd] Pu , Rd , Ra , Rb , Sc
```
**SM75 forms:** 4 class(es); see Appendix A for all operand templates.

### Predicate Instructions

#### `PLOP3`

**Description:** Predicate Logic Operation.

**Use:** Predicate logic operation with three inputs and an 8-bit LUT. It writes one or two predicate outputs and can combine predicates for branch conditions and masks.

**Form examples:**

```text
@[!]P PLOP3 [.LUTOnly] Pu , Pv , [!]Pp , [!]Pq , [!]Pr , uimm8 , vimm8
@[!]P PLOP3 [.LUTOnly] Pu , Pv , [!]Pp , c[bank][addr] [.SIGNONLY] , [!]Pr , uimm8 , vimm8
@[!]P PLOP3 [.LUTOnly] Pu , Pv , [!]Pp , Rb [.SIGNONLY] , [!]Pr , uimm8 , vimm8
```
**SM75 forms:** 14 class(es); see Appendix A for all operand templates.

#### `PSETP`

**Description:** Combine Predicates and Set Predicate.

**SM75 status:** Legacy predicate combine; SM75 uses `PLOP3`/`UPLOP3`.

**Use:** Legacy predicate set/combine mnemonic. On SM75 predicate logic is normally expressed with `PLOP3`/`UPLOP3`.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `P2R`

**Description:** Move Predicate Register To Register.

**Use:** Moves the predicate register file (P0..P6) into a GPR bitmask. Useful for capturing multiple predicate results into one register.

**Form examples:**

```text
@[!]P P2R [.B3B0] Rd , PR:Pr , Ra , c[bank][addr]
@[!]P P2R [.B3B0] Rd , PR:Pr , Ra , Rb
@[!]P P2R [.B3B0] Rd , PR:Pr , Ra , URb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `R2P`

**Description:** Move Register To Predicate Register.

**Use:** Moves bits of a GPR into the predicate register file. Useful for restoring predicates or implementing computed predicate masks.

**Form examples:**

```text
@[!]P R2P PR:PR , Ra [.B3B0] , c[bank][addr]
@[!]P R2P PR:PR , Ra [.B3B0] , Sb
@[!]P R2P PR:PR , Ra [.B3B0] , Rb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

### Load, Store, Cache, and Atomic Instructions

#### `LD`

**Description:** Load from generic Memory.

**Use:** Generic-memory load. The address is a 64-bit register pair plus an optional immediate offset; size/type modifiers select U8/S8/U16/S16/32/64/128 and cache policy.

**Form examples:**

```text
@[!]P LD [.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Rd , [ Ra + Ra_offset ] , [!]Pnz
@[!]P LD [.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Rd , [ RZ + Ra_offset ] , [!]Pnz
@[!]P LD [.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Rd , [ Ra [.U32ONLY] + UniformRa_URb + Ra_offset ] , [!]Pnz
```
**SM75 forms:** 10 class(es); see Appendix A for all operand templates.

#### `LDC`

**Description:** Load Constant.

**Use:** Load from constant memory into a GPR. The address selects a constant bank and offset; the uniform form can use uniform registers for the address.

**Form examples:**

```text
@[!]P LDC [.SZ_U8_S8_U16_S16_32_64] [.AdMode] Rd , c[bank][addr]
@[!]P LDC [.SZ_U8_S8_U16_S16_32_64] Rd , c[bank][addr]
```
**SM75 forms:** 4 class(es); see Appendix A for all operand templates.

#### `LDG`

**Description:** Load from Global Memory.

**Use:** Global-memory load. Supports immediate or uniform-register address offsets, cache policy (`.COP`), eviction/streaming hints, `.E` extended addressing and memory semantics. On Turing it is a variable-latency instruction and ptxas normally assigns a write scoreboard.

**Form examples:**

```text
@[!]P LDG [.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Pu , Rd , [ Ra + Ra_offset ] , [!]Pnz
@[!]P LDG [.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Pu , Rd , [ RZ + Ra_offset ] , [!]Pnz
@[!]P LDG [.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Pu , Rd , [ Ra [.U32ONLY] + UniformRa_URb + Ra_offset ] , [!]Pnz
```
**SM75 forms:** 10 class(es); see Appendix A for all operand templates.

#### `LDL`

**Description:** Load within Local Memory Window.

**Use:** Load from the local-memory window (per-thread stack/local memory).

**Form examples:**

```text
@[!]P LDL [.COP] [.SZ_U8_S8_U16_S16_32_64_128] Rd , [ Ra + Ra_offset ]
@[!]P LDL [.COP] [.SZ_U8_S8_U16_S16_32_64_128] Rd , [ RZ + Ra_offset ]
@[!]P LDL [.COP] [.SZ_U8_S8_U16_S16_32_64_128] Rd , [ Ra + UniformRa_URb + Ra_offset ]
```
**SM75 forms:** 3 class(es); see Appendix A for all operand templates.

#### `LDS`

**Description:** Load within Shared Memory Window.

**Use:** Load from shared memory. Supports immediate and uniform-register offsets and shared-memory cache/width modifiers.

**Form examples:**

```text
@[!]P LDS [.LDSSIZE_DIST] Rd , [ Ra [.STRIDE] + Ra_offset ]
@[!]P LDS [.LDSSIZE_DIST] Rd , [ RZ + Ra_offset ]
@[!]P LDS [.LDSSIZE_DIST] Rd , [ Ra [.STRIDE] + UniformRa_URb + Ra_offset ]
```
**SM75 forms:** 6 class(es); see Appendix A for all operand templates.

#### `LDSM`

**Description:** Load Matrix from Shared Memory with Element Size Expansion.

**Use:** Loads a matrix from shared memory with element-size expansion (`ldmatrix`). It loads 1, 2 or 4 8x8 matrices per warp depending on the form; destination is a register group.

**Form examples:**

```text
@[!]P LDSM [.LDSM_SZ] [.LDSM_MODE] [.LDSM_NUM] Rd , [ Ra + UniformRa_URb + Ra_offset ]
@[!]P LDSM [.LDSM_SZ] [.LDSM_MODE] [.LDSM_NUM] Rd , [ RZ + UniformRa_URb + Ra_offset ]
@[!]P LDSM [.LDSM_SZ] [.LDSM_MODE] [.LDSM_NUM] Rd , [ Ra + Ra_offset ]
```
**SM75 forms:** 4 class(es); see Appendix A for all operand templates.

#### `ST`

**Description:** Store to Generic Memory.

**Use:** Generic-memory store. Address and value width are encoded by the size suffix; the address is a 64-bit pair and the value is a register group.

**Form examples:**

```text
@[!]P ST [.E] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ Ra + Ra_offset ] , Rb
@[!]P ST [.E] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ RZ + Ra_offset ] , Rb
@[!]P ST [.E] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ Ra [.U32ONLY] + UniformRa_URc + Ra_offset ] , Rb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `STG`

**Description:** Store to Global Memory.

**Use:** Global-memory store. Supports immediate/uniform offsets, cache eviction policy, `.E` extended addressing, scope and memory-semantics modifiers. The source is a register group for 32/64/128-bit stores.

**Form examples:**

```text
@[!]P STG [.E] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ Ra + Ra_offset ] , Rb
@[!]P STG [.E] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ RZ + Ra_offset ] , Rb
@[!]P STG [.E] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ Ra [.U32ONLY] + UniformRa_URc + Ra_offset ] , Rb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `STL`

**Description:** Store to Local Memory.

**Use:** Store to local memory (per-thread stack/local window).

**Form examples:**

```text
@[!]P STL [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [ Ra + Ra_offset ] , Rb
@[!]P STL [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [ RZ + Ra_offset ] , Rb
@[!]P STL [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [ Ra + UniformRa_URc + Ra_offset ] , Rb
```
**SM75 forms:** 3 class(es); see Appendix A for all operand templates.

#### `STS`

**Description:** Store to Shared Memory.

**Use:** Store to shared memory; supports immediate/uniform offsets.

**Form examples:**

```text
@[!]P STS [.SZ_U8_S8_U16_S16_32_64_128] [ Ra [.STRIDE] + Ra_offset ] , Rb
@[!]P STS [.SZ_U8_S8_U16_S16_32_64_128] [ RZ + Ra_offset ] , Rb
@[!]P STS [.SZ_U8_S8_U16_S16_32_64_128] [ Ra [.STRIDE] + UniformRa_URc + Ra_offset ] , Rb
```
**SM75 forms:** 3 class(es); see Appendix A for all operand templates.

#### `MATCH`

**Description:** Match Register Values Across Thread Group.

**Use:** Compares a source register value across the warp and returns a lane mask of matching values. `.ANY` and `.ALL` modes differ in whether any/all matching lanes are considered.

**Form examples:**

```text
@[!]P MATCH [.ALLOnly] [.MATCH_SZ] Pu , Rd , Ra
@[!]P MATCH [.ANYONLY] [.MATCH_SZ] Rd , Ra
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `QSPC`

**Description:** Query Space.

**Use:** Queries the memory space of a generic address, returning a space code (for example global/shared/local) to a destination register.

**Form examples:**

```text
@[!]P QSPC [.E] [.QUERY_SPACE] Pu , Rd , [ Ra + Ra_offset ]
@[!]P QSPC [.E] [.QUERY_SPACE] Pu , Rd , [ RZ + Ra_offset ]
@[!]P QSPC [.E] [.QUERY_SPACE] Pu , Rd , [ Ra [.U32ONLY] + UniformRa_URb + Ra_offset ]
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `ATOM`

**Description:** Atomic Operation on Generic Memory.

**Use:** Atomic operation on generic memory. The operation (add/min/max/and/or/xor/CAS/exchange) and size are modifiers; a predicate reports success/result and the destination receives the old value when the form returns it.

**Form examples:**

```text
@[!]P ATOM [.E] [.AtomsOp] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ Ra + Ra_offset ] , Rb
@[!]P ATOM [.E] [.AtomsOp] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ RZ + Ra_offset ] , Rb
@[!]P ATOM [.E] [.CAS] [.COP] [.ATOMCASSZ] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ Ra + Ra_offset ] , Rb , Rc
```
**SM75 forms:** 9 class(es); see Appendix A for all operand templates.

#### `ATOMS`

**Description:** Atomic Operation on Shared Memory.

**Use:** Atomic operation on shared memory. Same operation/size model as `ATOM`, with shared-memory addressing and optional return value.

**Form examples:**

```text
@[!]P ATOMS [.AtomsOp] [.ATOMSSIZE] Rd , [ Ra [.STRIDE] + Ra_offset ] , Rb
@[!]P ATOMS [.AtomsOp] [.ATOMSSIZE] Rd , [ RZ + Ra_offset ] , Rb
@[!]P ATOMS [.CAS] [.ATOMSSIZE] Rd , [ Ra [.STRIDE] + Ra_offset ] , Rb , Rc
```
**SM75 forms:** 7 class(es); see Appendix A for all operand templates.

#### `ATOMG`

**Description:** Atomic Operation on Global Memory.

**Use:** Atomic operation on global memory. Same operation/size model as `ATOM`; supports global scope and cache/semantic modifiers.

**Form examples:**

```text
@[!]P ATOMG [.E] [.ATOMGOP_DIST] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ Ra + Ra_offset ] , Rb
@[!]P ATOMG [.E] [.ATOMGOP_DIST] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ RZ + Ra_offset ] , Rb
@[!]P ATOMG [.E] [.CAS] [.COP] [.ATOMCASSZ] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ Ra + Ra_offset ] , NonZeroRb , Rc
```
**SM75 forms:** 7 class(es); see Appendix A for all operand templates.

#### `RED`

**Description:** Reduction Operation on Generic Memory.

**Use:** Reduction operation (atomic update without returning the old value) on memory. Use it when only the side effect matters.

**Form examples:**

```text
@[!]P RED [.E] [.RedOp] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [ Ra + Ra_offset ] , Rb
@[!]P RED [.E] [.RedOp] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [ RZ + Ra_offset ] , Rb
@[!]P RED [.E] [.RedOp] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [ Ra [.U32ONLY] + UniformRa_URc + Ra_offset ] , Rb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `CCTL`

**Description:** Cache Control.

**Use:** Cache-control operation on generic/global memory: invalidate and/or write back lines at a chosen scope. It is used for memory-ordering and cache-maintenance sequences.

**Form examples:**

```text
@[!]P CCTL [.CONLY] [.COP_IVALL_IVALLP_WBALL_WBALLP]
@[!]P CCTL [.CACHE_D_U] [.COP_IVALL_IVALLP_WBALL_WBALLP]
@[!]P CCTL [.IONLY] [.COP_IVALL_IVALLP_WBALL_WBALLP]
```
**SM75 forms:** 7 class(es); see Appendix A for all operand templates.

#### `CCTLL`

**Description:** Cache Control.

**Use:** Local-memory cache-control operation; analogous to `CCTL` for the local window.

**Form examples:**

```text
@[!]P CCTLL [.COP_IVALL_WBALL]
@[!]P CCTLL [.COP_PF1_PF2_WB_IV_RS] [ RZ + UniformRa_URb ]
@[!]P CCTLL [.COP_PF1_PF2_WB_IV_RS] [ Ra + UniformRa_URb ]
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `ERRBAR`

**Description:** Error Barrier.

**Use:** Error barrier. Marks a boundary for asynchronous error reporting/ordering; used by internal/runtime code.

**Form example:**

```text
@[!]P ERRBAR
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `MEMBAR`

**Description:** Memory Barrier.

**Use:** Memory barrier with scope and semantics modifiers (CTA/GPU/SYS, weak/strong/constant/MMIO). Use it to order global/shared accesses across threads or the system.

**Form examples:**

```text
@[!]P MEMBAR [.MEMBAR_SEM] [.MEMBAR_SCO] [.MEMBAR_MMIO]
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `CCTLT`

**Description:** Texture Cache Control.

**Use:** Texture cache-control operation (invalidate/writeback texture cache lines).

**Form examples:**

```text
@[!]P CCTLT [.IVALLONLY]
@[!]P CCTLT [.CCTLTOp] NonZeroRb
@[!]P CCTLT [.CCTLTOp] NonZeroURb
```
**SM75 forms:** 4 class(es); see Appendix A for all operand templates.

### Uniform-Datapath Instructions

#### `R2UR`

**Description:** Move from Vector Register to a Uniform Register.

**Use:** Moves a vector GPR value into a uniform register (one value per warp). Use it to feed warp-uniform addresses/constants to uniform instructions.

**Form examples:**

```text
@[!]P R2UR [.ORONLY] Pu , URd , Ra
@[!]P R2UR Pu , URd , Ra
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `S2UR`

**Description:** Move Special Register to Uniform Register.

**Use:** Moves a special register into a uniform register.

**Form examples:**

```text
@[!]P S2UR PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , SpecialSRa
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `UBMSK`

**Description:** Uniform Bitfield Mask.

**Use:** Uniform bitfield mask. Operates on uniform registers and produces a uniform result.

**Form examples:**

```text
@[!]P UBMSK PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.CWMode] URd , URa , URb
@[!]P UBMSK PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.CWMode] URd , URa , Sb
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `UBREV`

**Description:** Uniform Bit Reverse.

**Use:** Uniform bit reverse.

**Form examples:**

```text
@[!]P UBREV PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , URb
@[!]P UBREV PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , Sb
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `UCLEA`

**Description:** Load Effective Address for a Constant.

**Use:** Uniform load-effective-address for a constant/offset; computes an address in the uniform datapath.

**Form examples:**

```text
@[!]P UCLEA PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , UniformUPu , URa , Sb , constSizeU04
@[!]P UCLEA PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , UniformUPu , URa , URb , constSizeU04
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `UFLO`

**Description:** Uniform Find Leading One.

**Use:** Uniform find-leading-one.

**Form examples:**

```text
@[!]P UFLO PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.FMT] [.SH] URd , UniformUPu , [~] URb
@[!]P UFLO PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.FMT] [.SH] URd , UniformUPu , Sb
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `UIADD3`

**Description:** Uniform Integer Addition.

**Use:** Uniform three-input integer add. `UIADD3.64` forms operate on 64-bit uniform values; `.X` forms consume uniform carry predicates.

**Form examples:**

```text
@[!]P UIADD3 PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , UniformUPu , UniformUPv , [-] URa , [-] URb , [-] URc
@[!]P UIADD3 PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , UniformUPu , UniformUPv , [-] URa , Sb , [-] URc
@[!]P UIADD3 PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.XONLY] URd , UniformUPu , UniformUPv , [~] URa , [~] URb , [~] URc , [!]UniformUPp , [!]UniformUPq
```
**SM75 forms:** 4 class(es); see Appendix A for all operand templates.

#### `UIADD3.64`

**Description:** Uniform Integer Addition.

**Use:** 64-bit uniform integer add form. It adds uniform register pairs and produces a 64-bit uniform result; `.X` handles carry-in.

**Form examples:**

```text
@[!]P UIADD3.64 PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , UniformUPu , UniformUPv , [-] URa , [-] URb , [-] URc
@[!]P UIADD3.64 PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , UniformUPu , UniformUPv , [-] URa , Sb , [-] URc
@[!]P UIADD3.64 PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.XONLY] URd , UniformUPu , UniformUPv , [~] URa , [~] URb , [~] URc , [!]UniformUPp , [!]UniformUPq
```
**SM75 forms:** 4 class(es); see Appendix A for all operand templates.

#### `UIMAD`

**Description:** Uniform Integer Multiplication.

**Use:** Uniform integer multiply-add. Wide forms produce 64-bit uniform results from 32-bit uniform operands.

**Form examples:**

```text
@[!]P UIMAD PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LOOnly] [.FMT] URd , URa , URb , [-] URc
@[!]P UIMAD PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LOOnly] [.FMT] URd , URa , URb , Sc
@[!]P UIMAD PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LOOnly] [.FMT] URd , URa , Sb , [-] URc
```
**SM75 forms:** 10 class(es); see Appendix A for all operand templates.

#### `UISETP`

**Description:** Integer Compare and Set Uniform Predicate.

**Use:** Uniform integer compare that writes uniform predicate registers (UP0..UP6); use uniform predicates for uniform branches/selects.

**Form examples:**

```text
@[!]P UISETP PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.ICmpAll] [.FMT] [.Bop] UniformUPu , UniformUPv , URa , URb , [!]UniformUPp
@[!]P UISETP PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.ICmpAll] [.FMT] [.Bop] UniformUPu , UniformUPv , URa , Sb , [!]UniformUPp
@[!]P UISETP PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.ICmpAll] [.FMT] [.Bop] [.EXONLY] UniformUPu , UniformUPv , URa , URb , [!]UniformUPp , [!]UniformUPr
```
**SM75 forms:** 4 class(es); see Appendix A for all operand templates.

#### `ULDC`

**Description:** Load from Constant Memory into a Uniform Register.

**Use:** Loads a constant-bank word into a uniform register, optionally with a uniform-register offset.

**Form examples:**

```text
@[!]P ULDC PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.SZ_U8_S8_U16_S16_32_64] URd , c[bank][addr]
@[!]P ULDC PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.SZ_U8_S8_U16_S16_32_64] URd , [ ZeroURa + Sa_offset ]
@[!]P ULDC PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.SZ_U8_S8_U16_S16_32_64] URd , [ NonZeroURa + Sa_offset ] , [!]UniformUPx
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `ULEA`

**Description:** Uniform Load Effective Address.

**Use:** Uniform load-effective-address: base plus scaled offset, with high-word/carry forms.

**Form examples:**

```text
@[!]P ULEA PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.HIONLY_lea] URd , UniformUPu , [-] URa , URb , Sc , scaleU5
@[!]P ULEA PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.HIONLY_lea] URd , UniformUPu , [-] URa , Sb , URc , scaleU5
@[!]P ULEA PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.HIONLY_lea] [.SX32ONLY] URd , UniformUPu , [-] URa , Sb , scaleU5
```
**SM75 forms:** 14 class(es); see Appendix A for all operand templates.

#### `ULOP`

**Description:** Logic Operation.

**SM75 status:** Legacy uniform logic; SM75 uses `ULOP3`.

**Use:** Legacy uniform logic mnemonic; use `ULOP3`.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `ULOP3`

**Description:** Logic Operation.

**Use:** Uniform three-input logic with an 8-bit LUT, acting on uniform registers.

**Form examples:**

```text
@[!]P ULOP3 PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LUTOnly] [.LOP_POP] UniformUPu , URd , URa , URb , URc , imm8 , [!]UniformUPp
@[!]P ULOP3 PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LUTOnly] [.LOP_POP] UniformUPu , URd , URa , Sb , URc , imm8 , [!]UniformUPp
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `ULOP32I`

**Description:** Logic Operation.

**SM75 status:** Immediate uniform logic; use `ULOP3`.

**Use:** Immediate uniform logic compatibility spelling; use `ULOP3`.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `UMOV`

**Description:** Uniform Move.

**Use:** Moves an immediate or uniform register into a uniform register.

**Form examples:**

```text
@[!]P UMOV PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , Sb
@[!]P UMOV PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , URb
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `UP2UR`

**Description:** Uniform Predicate to Uniform Register.

**Use:** Moves uniform predicate bits into a uniform register.

**Form examples:**

```text
@[!]P UP2UR PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.B3B0] URd , UPRONLY:UPR , URa , Sb
@[!]P UP2UR PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.B3B0] URd , UPRONLY:UPR , URa , URb
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `UPLOP3`

**Description:** Uniform Predicate Logic Operation.

**Use:** Uniform predicate logic with three inputs and an 8-bit LUT; writes uniform predicates.

**Form examples:**

```text
@[!]P UPLOP3 PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LUTOnly] UniformUPu , UniformUPv , [!]UniformUPp , [!]UniformUPq , [!]UniformUPr , uimm8 , vimm8
@[!]P UPLOP3 PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LUTOnly] UniformUPu , UniformUPv , [!]UniformUPp , URb [.SIGNONLY] , [!]UniformUPr , uimm8 , vimm8
@[!]P UPLOP3 PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LUTOnly] UniformUPu , UniformUPv , [!]UniformUPp , URb [.SIGNONLY] , URc [.SIGNONLY] , uimm8 , vimm8
```
**SM75 forms:** 4 class(es); see Appendix A for all operand templates.

#### `UPOPC`

**Description:** Uniform Population Count.

**Use:** Uniform population count.

**Form examples:**

```text
@[!]P UPOPC PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , [~] URb
@[!]P UPOPC PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , Sb
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `UPRMT`

**Description:** Uniform Byte Permute.

**Use:** Uniform byte permute of uniform registers.

**Form examples:**

```text
@[!]P UPRMT PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.IDXOnly] URd , URa , Sb , URc
@[!]P UPRMT PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.IDXOnly] URd , URa , URb , URc
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `UPSETP`

**Description:** Uniform Predicate Logic Operation.

**SM75 status:** Legacy uniform predicate combine; use `UPLOP3`/`UISETP`.

**Use:** Legacy uniform predicate combine; use `UPLOP3`/`UISETP`.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `UR2UP`

**Description:** Uniform Register to Uniform Predicate.

**Use:** Moves bits of a uniform register into uniform predicates.

**Form examples:**

```text
@[!]P UR2UP PREDICATE @[!]UniformPredicate(UPT):UPg Opcode UPRONLY:UPR , URa [.B3B0] , Sb
@[!]P UR2UP PREDICATE @[!]UniformPredicate(UPT):UPg Opcode UPRONLY:UPR , URa [.B3B0] , URb
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `USEL`

**Description:** Uniform Select.

**Use:** Uniform select under a uniform predicate.

**Form examples:**

```text
@[!]P USEL PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , URa , URb , [!]UniformUPp
@[!]P USEL PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , URa , Sb , [!]UniformUPp
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `USGXT`

**Description:** Uniform Sign Extend.

**Use:** Uniform sign-extend/bitfield sign extension.

**Form examples:**

```text
@[!]P USGXT PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.CWMode] [.FMT] URd , URa , URb
@[!]P USGXT PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.CWMode] [.FMT] URd , URa , Sb
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `USHF`

**Description:** Uniform Funnel Shift.

**Use:** Uniform funnel shift; same left/right, width and `.HI` model as `SHF` but on uniform registers.

**Form examples:**

```text
@[!]P USHF PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.SDIR] [.CWMode] [.FMT_shf] [.HILO] URd , URa , URb , URc
@[!]P USHF PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.SDIR] [.CWMode] [.FMT_shf] [.HILO] URd , URa , URb , Sc
@[!]P USHF PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.SDIR] [.CWMode] [.FMT_shf] [.HILO] URd , URa , Sb , URc
```
**SM75 forms:** 3 class(es); see Appendix A for all operand templates.

#### `USHL`

**Description:** Uniform Left Shift.

**SM75 status:** Legacy uniform shift-left; SM75 uses `USHF`.

**Use:** Legacy uniform shift-left; use `USHF`.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `USHR`

**Description:** Uniform Right Shift.

**SM75 status:** Legacy uniform shift-right; SM75 uses `USHF`.

**Use:** Legacy uniform shift-right; use `USHF`.

**SM75 forms:** none as a separate Rosetta base opcode; see the alias mapping and the related base instruction.

#### `VOTEU`

**Description:** Voting across SIMD Thread Group with Results in Uniform Destina.

**Use:** Warp vote with the result delivered to a uniform destination/predicate. Use it for warp-uniform ballot/any/all results consumed by the uniform datapath.

**Form examples:**

```text
@[!]P VOTEU [.VoteOp] URd , UniformUPu , [!]Pp
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

### Texture Instructions

#### `TEX`

**Description:** Texture Fetch.

**Use:** Texture fetch. Operands include a texture/sampler handle or bindless pointer, coordinates/derivatives and a destination register group (`.R/.G/.B/.A` components). Supports LOD, offset, cache and dependency modifiers.

**Form examples:**

```text
@[!]P TEX [.F16RM] [.LODLC] [.AOFFI] [.DC] [.COP] [.NDV] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , bank5 , tsPtrIdx , paramA , wmsk
@[!]P TEX [.BONLY] [.F16RM] [.LODLC] [.AOFFI] [.DC] [.COP] [.NDV] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , bank5 , tsPtrIdx , paramA , wmsk
@[!]P TEX [.BONLY] [.F16RM] [.LODLC] [.AOFFI] [.DC] [.COP] [.NDV] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , paramA , wmsk
```
**SM75 forms:** 10 class(es); see Appendix A for all operand templates.

#### `TLD`

**Description:** Texture Load.

**Use:** Texture load without full sampling/filtering; reads texel data at integer coordinates with LOD/offset controls.

**Form examples:**

```text
@[!]P TLD [.F16RM] [.LODLC_LL_LZ] [.AOFFI] [.COP] [.MS] [.CL] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D_3D:paramA , wmsk
@[!]P TLD [.BONLY] [.F16RM] [.LODLC_LL_LZ] [.AOFFI] [.COP] [.MS] [.CL] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D_3D:paramA , wmsk
@[!]P TLD [.BONLY] [.F16RM] [.LODLC_LL_LZ] [.AOFFI] [.COP] [.MS] [.CL] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D_3D:paramA , wmsk
```
**SM75 forms:** 10 class(es); see Appendix A for all operand templates.

#### `TLD4`

**Description:** Texture Load 4.

**Use:** Four-texel gather load. Fetches the four texels around a coordinate for bilinear filtering; the destination holds the four values.

**Form examples:**

```text
@[!]P TLD4 [.TexComp] [.F16RM] [.TOFF] [.DC] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_CUBE_ARRAY_CUBE_2D:paramA , wmsk
@[!]P TLD4 [.TexComp] [.BONLY] [.F16RM] [.TOFF] [.DC] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_CUBE_ARRAY_CUBE_2D:paramA , wmsk
@[!]P TLD4 [.TexComp] [.BONLY] [.F16RM] [.TOFF] [.DC] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , PARAMA_ARRAY_2D_CUBE_ARRAY_CUBE_2D:paramA , wmsk
```
**SM75 forms:** 10 class(es); see Appendix A for all operand templates.

#### `TMML`

**Description:** Texture MipMap Level.

**Use:** Texture mip-map level query/operation; returns or uses mip level information for a texture.

**Form examples:**

```text
@[!]P TMML [.LODOnly] [.NDV] [.NODEP] Rd2 , Rd , Ra , Rb , bank5 , tsPtrIdx , paramA , wmsk
@[!]P TMML [.BONLY] [.LODOnly] [.NDV] [.NODEP] Rd2 , Rd , Ra , NonZeroRb , bank5 , tsPtrIdx , paramA , wmsk
@[!]P TMML [.BONLY] [.LODOnly] [.NDV] [.NODEP] Rd2 , Rd , Ra , NonZeroRb , paramA , wmsk
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `TXD`

**Description:** Texture Fetch With Derivatives.

**Use:** Texture fetch with explicit derivatives; use when LOD is computed from screen-space/derivative inputs.

**Form examples:**

```text
@[!]P TXD [.F16RM] [.LC] [.AOFFI] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D:paramA , wmsk
@[!]P TXD [.BONLY] [.F16RM] [.LC] [.AOFFI] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D:paramA , wmsk
@[!]P TXD [.BONLY] [.F16RM] [.LC] [.AOFFI] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D:paramA , wmsk
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `TXQ`

**Description:** Texture Query.

**Use:** Texture query. Returns texture dimensions/format/level properties to the destination.

**Form examples:**

```text
@[!]P TXQ [.NODEP] Rd2 , Rd , Ra , TXQQUERY:query , bank5 , tsPtrIdx , wmsk
@[!]P TXQ [.BONLY] [.NODEP] Rd2 , Rd , Ra , TXQQUERY:query , bank5 , tsPtrIdx , wmsk
@[!]P TXQ [.BONLY] [.NODEP] Rd2 , Rd , Ra , TXQQUERY:query , wmsk
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

### Surface Instructions

#### `SUATOM`

**Description:** Atomic Op on Surface Memory.

**Use:** Atomic operation on a surface object. The surface descriptor and byte/texel address are operands; operation and size are modifiers.

**Form examples:**

```text
@[!]P SUATOM [.DOnly] [.BA] [.Dim1] [.CAS] [.COP] [.ATOMCASSZ] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , Rb , bank5 , tsPtrIdx
@[!]P SUATOM [.DOnly] [.BA] [.Dim1] [.CAS] [.COP] [.ATOMCASSZ] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , Rb , NonZeroRc
@[!]P SUATOM [.DOnly] [.BA] [.Dim1] [.CAS] [.COP] [.ATOMCASSZ] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , Rb , bank5 , hdrtblbase6 , tid8
```
**SM75 forms:** 8 class(es); see Appendix A for all operand templates.

#### `SULD`

**Description:** Surface Load.

**Use:** Surface load. Reads bytes/texels from a surface descriptor with dimensional/size/clamp/cache modifiers.

**Form examples:**

```text
@[!]P SULD [.DOnly] [.BA] [.Dim1] [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , bank5 , tsPtrIdx
@[!]P SULD [.DOnly] [.BA] [.Dim1] [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , NonZeroRc
@[!]P SULD [.DOnly] [.BA] [.Dim1] [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , bank5 , hdrtblbase6 , tid8
```
**SM75 forms:** 8 class(es); see Appendix A for all operand templates.

#### `SURED`

**Description:** Reduction Op on Surface Memory.

**Use:** Surface reduction operation (atomic update without a returned old value).

**Form examples:**

```text
@[!]P SURED [.DOnly] [.BA] [.Dim1] [.RedOp] [.COP] [.SURFACESIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] [ Ra ] , Rb , bank5 , tsPtrIdx
@[!]P SURED [.DOnly] [.BA] [.Dim1] [.RedOp] [.COP] [.SURFACESIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] [ Ra ] , Rb , NonZeroRc
@[!]P SURED [.DOnly] [.BA] [.Dim1] [.RedOp] [.COP] [.SURFACESIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] [ Ra ] , Rb , bank5 , hdrtblbase6 , tid8
```
**SM75 forms:** 4 class(es); see Appendix A for all operand templates.

#### `SUST`

**Description:** Surface Store.

**Use:** Surface store. Writes bytes/texels to a surface descriptor; size, clamp, cache and dimensional modifiers apply.

**Form examples:**

```text
@[!]P SUST [.DOnly] [.BA] [.Dim1] [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.Clamp1] [ Ra ] , Rb , bank5 , tsPtrIdx
@[!]P SUST [.DOnly] [.BA] [.Dim1] [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.Clamp1] [ Ra ] , Rb , NonZeroRc
@[!]P SUST [.DOnly] [.BA] [.Dim1] [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.Clamp1] [ Ra ] , Rb , bank5 , hdrtblbase6 , tid8
```
**SM75 forms:** 8 class(es); see Appendix A for all operand templates.

### Control-Flow and Convergence Instructions

#### `BMOV`

**Description:** Move Convergence Barrier State.

**Use:** Moves or clears convergence-barrier state. `BMOV.32.CLEAR RZ, B0` clears barrier B0 before a `BSSY` region.

**Form examples:**

```text
@[!]P BMOV [.ONLY32] [.CLEAR_DIST] Rd , CBU_STATE_DIST:cbu_state
@[!]P BMOV [.ONLY32] [.CLEARONLY] BD:barReg , BD:Ba
@[!]P BMOV [.ONLY32] BD:barReg , CBU_STATE_NONBAR_DIST:cbu_state
```
**SM75 forms:** 14 class(es); see Appendix A for all operand templates.

#### `BPT`

**Description:** BreakPoint/Trap.

**Use:** Breakpoint/trap. A debugger-visible trap; the wait variant waits for the debugger/runtime.

**Form examples:**

```text
@[!]P BPT [.BPT_PAUSE_TRAP_PAUSE_QUIET] Sb
@[!]P BPT [.BPT_INT_DRAIN] Sb
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `BRA`

**Description:** Relative Branch.

**Use:** PC-relative branch. The immediate offset is relative to the instruction after the branch; a guard predicate controls whether it is taken. Use `BRA.U`/other forms only as emitted by the toolchain.

**Form examples:**

```text
@[!]P BRA [.DEPTH] [.COND] [!]Pp , RsImm
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `BREAK`

**Description:** Break out of the Specified Convergence Barrier.

**Use:** Breaks out of the current convergence-barrier region. Used with `BSSY`/`BSYNC` for non-structured control flow.

**Form examples:**

```text
@[!]P BREAK [!]Pp , BD:barReg
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `BRX`

**Description:** Relative Branch Indirect.

**Use:** Relative branch with a register-provided target/offset.

**Form examples:**

```text
@[!]P BRX [.DEPTH] [!]Pp , Ra Ra_offset
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `BRXU`

**Description:** Relative Branch with Uniform Register Based Offset.

**Use:** Relative branch with a uniform-register-provided target/offset.

**Form examples:**

```text
@[!]P BRXU [.DEPTH] [.COND] [!]Pp , URa UR_offset
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `BSSY`

**Description:** Barrier Set Convergence Synchronization Point.

**Use:** Sets a convergence synchronization point: `BSSY Bn, target`. Threads that diverge inside the region reconverge at the target after `BSYNC`.

**Form examples:**

```text
@[!]P BSSY [!]Pp , BD:barReg , RSa
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `BSYNC`

**Description:** Synchronize Threads on a Convergence Barrier.

**Use:** Synchronizes the threads associated with convergence barrier `Bn`. Must match the `BSSY` region.

**Form examples:**

```text
@[!]P BSYNC [!]Pp , BD:barReg
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `CALL`

**Description:** Call Function.

**Use:** Calls a function at a relative or absolute target. The return address is written to a register; use `RET` to return.

**Form examples:**

```text
@[!]P CALL [.ABSONLY] [.CALL_DEPTH] [!]Pp , c[bank][addr]
@[!]P CALL [.ABSONLY] [.CALL_DEPTH] [!]Pp , Sa
@[!]P CALL [.ABSONLY] [.CALL_DEPTH] [!]Pp , Ra Ra_offset
```
**SM75 forms:** 7 class(es); see Appendix A for all operand templates.

#### `EXIT`

**Description:** Exit Program.

**Use:** Exits the current thread/program. A guard predicate makes it a conditional early exit.

**Form examples:**

```text
@[!]P EXIT [.EXIT_MODE] [.NO_ATEXIT] [!]Pp
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `JMP`

**Description:** Absolute Jump.

**Use:** Absolute jump to an immediate or constant-provided address.

**Form examples:**

```text
@[!]P JMP [.DEPTH] [.COND] [!]Pp , c[bank][addr]
@[!]P JMP [.DEPTH] [.COND] [!]Pp , Sa
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `JMX`

**Description:** Absolute Jump Indirect.

**Use:** Absolute jump through a register-held address.

**Form examples:**

```text
@[!]P JMX [.DEPTH] [!]Pp , Ra Ra_offset
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `JMXU`

**Description:** Absolute Jump with Uniform Register Based Offset.

**Use:** Absolute jump through a uniform-register-held address.

**Form examples:**

```text
@[!]P JMXU [.DEPTH] [.COND] [!]Pp , URa UR_offset
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `KILL`

**Description:** Kill Thread.

**Use:** Kills/discards the current thread. In compute kernels it is normally avoided in favor of predicated execution/`EXIT`.

**Form examples:**

```text
@[!]P KILL [!]Pp
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `NANOSLEEP`

**Description:** Suspend Execution.

**Use:** Suspends the current thread for a requested duration (nanoseconds).

**Form examples:**

```text
@[!]P NANOSLEEP [.RAND] [.OPTIONAL_WARP] [!]Pp , c[bank][addr]
@[!]P NANOSLEEP [.RAND] [.OPTIONAL_WARP] [!]Pp , Sb
@[!]P NANOSLEEP [.RAND] [.OPTIONAL_WARP] [!]Pp , Rb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `RET`

**Description:** Return From Subroutine.

**Use:** Returns from a called function; absolute/relative and uniform-address forms exist.

**Form examples:**

```text
@[!]P RET [.ABSONLY_ret] [.RET_DEPTH] [!]Pp , Ra Ra_offset
@[!]P RET [.ABSONLY_ret] [.RET_DEPTH] [!]Pp , URa Sa_offset
@[!]P RET [.RELONLY] [.RET_DEPTH] [!]Pp , Ra RRa_offset
```
**SM75 forms:** 4 class(es); see Appendix A for all operand templates.

#### `RPCMOV`

**Description:** PC Register Move.

**Use:** Moves to/from the PC (program-counter) register, with immediate, constant or uniform source forms.

**Form examples:**

```text
@[!]P RPCMOV [.ONLY64_bmov] RPCONLY:Rpc , c[bank][addr]
@[!]P RPCMOV [.ONLY64_bmov] RPCONLY:Rpc , Sb
@[!]P RPCMOV [.ONLY64_bmov] RPCONLY:Rpc , URb
```
**SM75 forms:** 10 class(es); see Appendix A for all operand templates.

#### `RTT`

**Description:** Return From Trap.

**Use:** Return from trap (debug/trap handler path).

**Form example:**

```text
@[!]P RTT
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `WARPSYNC`

**Description:** Synchronize Threads in Warp.

**Use:** Synchronizes the active threads in a warp at a specified convergence mask.

**Form examples:**

```text
@[!]P WARPSYNC [!]Pp , c[bank][addr]
@[!]P WARPSYNC [!]Pp , Sb
@[!]P WARPSYNC [!]Pp , Rb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `YIELD`

**Description:** Yield Control.

**Use:** Yields the warp scheduler; used in spin-wait / polling sequences.

**Form examples:**

```text
@[!]P YIELD [!]Pp
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

### Miscellaneous and System Instructions

#### `B2R`

**Description:** Move Barrier To Register.

**Use:** Moves convergence-barrier state (barrier/result/warp fields) into a register.

**Form examples:**

```text
@[!]P B2R [.BarmdBAR] Rd , barname
@[!]P B2R [.BarmdRESULT] Rd , Pu
@[!]P B2R [.BarmdWARP] Rd
```
**SM75 forms:** 3 class(es); see Appendix A for all operand templates.

#### `BAR`

**Description:** Barrier Synchronization.

**Use:** CTA-level barrier synchronization. Variants perform arrive, red (arrive with count) and sync; operands are barrier id and optional thread count.

**Form examples:**

```text
@[!]P BAR [.BarArv] Sb , Sc
@[!]P BAR [.BarArv] Sb , Rc
@[!]P BAR [.BarArv] Rb , Sc
```
**SM75 forms:** 26 class(es); see Appendix A for all operand templates.

#### `CS2R`

**Description:** Move Special Register to Register.

**Use:** Moves a special register (for example `SRZ`, clock or performance counter) to a GPR, often as a 64-bit pair.

**Form examples:**

```text
@[!]P CS2R [.QInteger] Rd , SpecialSRa
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `DEPBAR`

**Description:** Dependency Barrier.

**Use:** Dependency barrier for scoreboard/async operations. `DEPBAR.LE` waits until a scoreboard count is at or below a limit.

**Form examples:**

```text
@[!]P DEPBAR [.LEONLY] Scoreboard:sbidx , cnt , scoreboard_list
@[!]P DEPBAR scoreboard_list
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `GETLMEMBASE`

**Description:** Get Local Memory Base Address.

**Use:** Reads the local-memory base address into a register.

**Form examples:**

```text
@[!]P GETLMEMBASE Rd
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `LEPC`

**Description:** Load Effective PC.

**Use:** Loads the effective PC into a destination register.

**Form examples:**

```text
@[!]P LEPC Rd
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `NOP`

**Description:** No Operation.

**Use:** No operation. It consumes an issue slot; useful for alignment/padding and occasionally for hazard spacing.

**Form example:**

```text
@[!]P NOP
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `PMTRIG`

**Description:** Performance Monitor Trigger.

**Use:** Triggers a performance-monitor event. Used by profiling/runtime instrumentation.

**Form examples:**

```text
@[!]P PMTRIG [!]Pp , imm
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `R2B`

**Description:** Move Register to Barrier.

**Use:** Moves a register value into convergence-barrier state.

**Form examples:**

```text
@[!]P R2B [.MODE_BAR_WARP] barname , Rb
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `S2R`

**Description:** Move Special Register to Register.

**Use:** Moves a special register (thread id, clock, lane mask, etc.) into a GPR. `S2R` is variable-latency; use a scoreboard for the result.

**Form examples:**

```text
@[!]P S2R Rd , SpecialSRa
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `SETCTAID`

**Description:** Set CTA ID.

**Use:** Sets the CTA id used by the thread/CTA identity state (specialized runtime/warp-specialization use).

**Form examples:**

```text
@[!]P SETCTAID [.CTA_DIM] Ra
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `SETLMEMBASE`

**Description:** Set Local Memory Base Address.

**Use:** Sets the local-memory base address register.

**Form examples:**

```text
@[!]P SETLMEMBASE Ra
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `VOTE`

**Description:** Vote Across SIMD Thread Group.

**Use:** Warp vote (ballot/any/all/uni) across active threads. It returns a lane mask or predicate result; use `VOTEU` when the result is consumed in the uniform datapath.

**Form examples:**

```text
@[!]P VOTE [.VoteOp] Rd , Pu , [!]Pp
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

### Turing/Internal, Graphics, and Ray-Tracing Instructions

#### `AL2P`

**Description:** Internal address/pointer conversion helper recognized for SM75..

**Use:** Internal address/pointer conversion helper recognized by nvdisasm for SM75; not in the public Turing opcode table.

**Form examples:**

```text
@[!]P AL2P [.AIO] [.AInteger] Rd , Ra , Ra_offset
@[!]P AL2P [.AIO] [.AInteger] Rd , RZ , Ra_offset
```
**SM75 forms:** 2 class(es); see Appendix A for all operand templates.

#### `ALD`

**Description:** Address-based load (internal/graphics addressing form)..

**Use:** Address-based load form used by internal/graphics code. It is not a normal `LDG/LDS` replacement; see the SM75 forms for operand layout.

**Form examples:**

```text
@[!]P ALD [.AIO] [.PHYSONLY] [.ONLY32] Rd , A:srcAttr[ Ra ] , Rb
@[!]P ALD [.AIO] [.AInteger] Rd , A:srcAttr[ URa + URa_offset ] , Rb
@[!]P ALD [.AIO] [.PONLY] [.AInteger] Rd , A:srcAttr[ URa + URa_offset ] , ZeroRb
```
**SM75 forms:** 6 class(es); see Appendix A for all operand templates.

#### `AST`

**Description:** Address-based store (internal/graphics addressing form)..

**Use:** Address-based store form used by internal/graphics code.

**Form examples:**

```text
@[!]P AST [.PHYSONLY] [.ONLY32] A:srcAttr[ Ra ] , Rb , Rc
@[!]P AST [.AInteger] A:srcAttr[ URa + URa_offset ] , Rb , Rc
@[!]P AST [.PONLY] [.AInteger] A:srcAttr[ URa + URa_offset ] , Rb , Rc
```
**SM75 forms:** 6 class(es); see Appendix A for all operand templates.

#### `CSMTEST`

**Description:** Clip/scissor/sample-mask test helper (graphics-oriented internal instruction)..

**Use:** Clip/scissor/sample-mask test helper (graphics). Not normally usable from CUDA compute.

**Form examples:**

```text
@[!]P CSMTEST [.VOP] [.CCMP_DIST] [.Bop] Pu , Pv , Sa , [!]Pp
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `FOOTPRINT`

**Description:** Compute a memory-footprint / access window for a texture or surface operation..

**Use:** Texture/surface footprint computation helper; compiler/runtime use for texture accesses.

**Form examples:**

```text
@[!]P FOOTPRINT [.MODE_FOOTPRINT] [.LODCTRL] [.LODLC] [.NDV] [.NODEP] Pu , NonZeroRd2 , NonZeroRd , Ra , Rb , bank5 , tsPtrIdx , PARAMA_2D_3D:paramA
@[!]P FOOTPRINT [.BONLY] [.MODE_FOOTPRINT] [.LODCTRL] [.LODLC] [.NDV] [.NODEP] Pu , NonZeroRd2 , NonZeroRd , Ra , NonZeroRb , bank5 , tsPtrIdx , PARAMA_2D_3D:paramA
@[!]P FOOTPRINT [.BONLY] [.MODE_FOOTPRINT] [.LODCTRL] [.LODLC] [.NDV] [.NODEP] Pu , NonZeroRd2 , NonZeroRd , Ra , NonZeroRb , PARAMA_2D_3D:paramA
```
**SM75 forms:** 10 class(es); see Appendix A for all operand templates.

#### `IDE`

**Description:** Indexed data-element helper (internal/graphics-oriented instruction)..

**Use:** Indexed data-element helper; an internal/graphics-oriented instruction with no public semantics beyond the Rosetta form.

**Form examples:**

```text
@[!]P IDE [.IDEAction] Sb
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `IPA`

**Description:** Interpolate a pixel attribute (graphics interpolator instruction)..

**Use:** Pixel-attribute interpolation. Graphics shader instruction; not used in compute kernels.

**Form examples:**

```text
@[!]P IPA [.MODE] [.MSI_CENTER_CENTROID] Rd , Pu , A:srcAttr[ attr ]
@[!]P IPA [.MODE] [.OFFSETONLY] Rd , Pu , A:srcAttr[ attr ] , c[bank][addr]
@[!]P IPA [.MODE] [.OFFSETONLY] Rd , Pu , A:srcAttr[ attr ] , Sb
```
**SM75 forms:** 7 class(es); see Appendix A for all operand templates.

#### `ISBERD`

**Description:** Indexed surface-byte element read (surface/graphics helper)..

**Use:** Indexed surface-byte element read; surface/graphics helper.

**Form examples:**

```text
@[!]P ISBERD [.AIO] [.BASE] [.SKEW] [.ISBERD_SZ] Rd , [ Ra ]
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `ISBEWR`

**Description:** Indexed surface-byte element write (surface/graphics helper)..

**Use:** Indexed surface-byte element write; surface/graphics helper.

**Form examples:**

```text
@[!]P ISBEWR [.OONLY] [.ISBEWR_BASE] [.SKEW] [.ISBERD_SZ] [ Ra ] , Rb
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `LDTRAM`

**Description:** Load via a trace/ray/memory path; internal SM75 instruction (availability varies by SKU)..

**Use:** Trace/ray-memory load path present in the SM75 specification; hardware/driver support depends on the Turing SKU and toolchain.

**Form examples:**

```text
@[!]P LDTRAM [.MODE_ldtram] Rd , A:srcAttr[ URa + URa_offset ]
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `NANOTRAP`

**Description:** Trap/debug variant associated with `NANOSLEEP`; used by debuggers/runtime..

**Use:** Debug/trap variant paired with `NANOSLEEP`; used by debuggers/runtime.

**Form examples:**

```text
@[!]P NANOTRAP [.RAND] [!]Pp , c[bank][addr]
@[!]P NANOTRAP [.RAND] [!]Pp , Sb
@[!]P NANOTRAP [.RAND] [!]Pp , Rb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `OUT`

**Description:** Output primitive/vertex attribute (graphics pipeline instruction)..

**Use:** Graphics output primitive/vertex attribute instruction.

**Form examples:**

```text
@[!]P OUT [.CUTONLY] Rd , Ra , ZeroRb
@[!]P OUT [.TYPE_EMIT_THEN_CUT_EMIT] Rd , Ra , Sb
@[!]P OUT [.TYPE_EMIT_THEN_CUT_EMIT] Rd , Ra , Rb
```
**SM75 forms:** 5 class(es); see Appendix A for all operand templates.

#### `PIXLD`

**Description:** Pixel/attribute load helper (graphics pipeline instruction)..

**Use:** Pixel/attribute load helper used by graphics shaders.

**Form examples:**

```text
@[!]P PIXLD [.PIXLD_MODE] Rd , Pu
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `SCATTER`

**Description:** Scatter-style store helper; graphics/ray-oriented SM75 instruction..

**Use:** Scatter-style store helper; graphics/ray-oriented SM75 instruction.

**Form examples:**

```text
@[!]P SCATTER [.MODE_scatter] [.IDXSIZE] Rd , Ra , Rb , Rc , vecidx , mask
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `TTUCCTL`

**Description:** Texture/tensor-unit cache-control instruction; internal Turing ray/texture path..

**Use:** Texture/tensor-unit cache control; internal Turing traversal path.

**Form examples:**

```text
@[!]P TTUCCTL [.IVALLONLY_ttucctl]
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `TTUGO`

**Description:** Texture/tensor-unit traversal launch/go instruction..

**Use:** Texture/tensor-unit traversal launch instruction.

**Form example:**

```text
@[!]P TTUGO
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `TTULD`

**Description:** Texture/tensor-unit load instruction..

**Use:** Texture/tensor-unit load instruction.

**Form examples:**

```text
@[!]P TTULD [.CLOSE] Pu , Rd2 , Rd , TTU:ttuAddr[ ImmU16 ]
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `TTUMACROFUSE`

**Description:** Texture/tensor-unit macro-fusion control instruction..

**Use:** Texture/tensor-unit macro-fusion control.

**Form examples:**

```text
@[!]P TTUMACROFUSE Sb
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `TTUOPEN`

**Description:** Texture/tensor-unit open/initialize instruction..

**Use:** Texture/tensor-unit open/initialize instruction.

**Form examples:**

```text
@[!]P TTUOPEN [.DUAL]
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

#### `TTUST`

**Description:** Texture/tensor-unit store instruction..

**Use:** Texture/tensor-unit store instruction.

**Form examples:**

```text
@[!]P TTUST TTU:ttuAddr[ ImmU16 ] , Rb , Rc
```
**SM75 forms:** 1 class(es); see Appendix A for all operand templates.

## 5. Worked SASS examples

These examples use the same syntax `nvdisasm` prints. Control words are omitted; they are the upper 23 bits of each 128-bit word and must be chosen separately.

### 64-bit add with carry

```text
IADD3   R4, P0, R4, R6, RZ ;
IADD3.X R5, R5, R7, RZ, P0, !PT ;
```
The first instruction adds the low words and writes carry `P0`; the `.X` form consumes that carry for the high word. The second predicate (`!PT`) discards the carry-out.

### 32x32 -> 64 multiply and address generation

```text
IMAD.WIDE.U32 R10, R4, R8, R6 ;
```
Computes `R10:R11 = R4 * R8 + R6:R7`. With `RZ` as the addend it is a pure 32x32 -> 64 multiply; with a pointer pair as the addend it forms an address.

### Logic with a LUT

```text
LOP3.LUT R4, R4, 0xee, RZ, 0x3c, !PT ;
LOP3.LUT R5, R5, R6, RZ, 0xc0, !PT ;
```
`0x3c` is XOR, `0xc0` is AND, `0xfc` is OR and `0x0f` is NOT for the two-input case with the third input zero. A four-input-free truth table is selected entirely by the 8-bit LUT.

### Funnel shifts

```text
SHF.L.U32   R4, R4, 0xd, RZ ;
SHF.R.U32.HI R5, RZ, 0x13, R7 ;
SHF.L.U64.HI R6, R4, 0xd, R7 ;
SHF.R.U64   R4, R4, 0xd, R7 ;
```
`SHF` forms a 64-bit value from `Rc:Ra`, shifts it, and selects the low or high 32-bit result with `.HI`. `SHF.L.U64.HI`/`SHF.R.U64` are the high/low building blocks for 64-bit shifts and rotates.

### Compare and predicated exit

```text
ISETP.GE.U32.AND P0, PT, R0, c[0x0][0x18c], PT ;
@P0 EXIT ;
```
`ISETP` writes predicates; the guard predicate on `EXIT` makes the exit conditional.

### Predicate logic and branch

```text
PLOP3.LUT P1, PT, P1, P0, PT, 0x8, 0x0 ;
PLOP3.LUT P0, PT, P1, P0, PT, 0x8, 0x0 ;
@P1 BRA target ;
```
A ptxas-style branch sequence can combine a freshly computed predicate with a persistent branch-enable predicate. `0x8` in this form is used to implement the `~A & B` combination with `C=PT`.

### Convergence barrier

```text
BMOV.32.CLEAR RZ, B0 ;
BSSY B0, .L_after ;
.L_target:
    ...
    @P1 BRA .L_target ;
    BSYNC B0 ;
.L_after:
```
The `BSSY` target is the instruction after the matching `BSYNC`. Threads that diverge to `.L_target` remain inside the region and reconverge at `BSYNC`. Use one region per branch instead of one giant region for many branches.

### Special register and scoreboard wait

```text
S2R R0, SR_TID.X ;             # writes scoreboard 0
IMAD R0, R1, R3, R0 ;          # wait mask bit 0 before issuing
```
`S2R` is variable-latency. The control word of the consumer must include the scoreboard bit in its wait mask; the stall field alone does not guarantee the special-register read has completed.

### Global load and store

```text
LDG.E.64 R4, [R2] ;
STG.E.64.SYS [R2], R4 ;
```
Memory instructions use a 64-bit address pair and an optional immediate offset. Width/type and cache/semantic modifiers select 8/16/32/64/128-bit and scope behavior.

### Special-register and uniform examples

```text
S2UR UR4, SR_CTAID.X ;
UIMAD UR6, UR4, UR8, UR10 ;
ULEA UR8, UR6, UR10, 0x2 ;
```
Uniform instructions execute once per warp and use `UR` registers; use them for warp-uniform addresses, loop counters, and constants. Check the exact `U*` form in Appendix A; not every vector form has a uniform counterpart.

## Appendix A. Complete SM75 instruction-class inventory

This appendix lists all **898** SM75 classes found in the Rosetta specification. A class is a specific operand/modifier form. `fmt` is a normalized operand template; `[.X]` means an allowed modifier group, not a literal string. Class and SIDL names are included so you can look up the exact encoding in the SM75 Rosetta data or match `nvdisasm -hex` output.

### FADD (5 classes)

- `fadd__RRC_RC` — SIDL `FADD_c` — `[.FTZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] c[bank][addr]`
- `fadd__RRCx_RCx` — SIDL `FADD_CXc` — `[.FTZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] c[bank][addr]`
- `fadd__RRI_RI` — SIDL `FADD_Imm` — `[.FTZ] [.Round1] [.SAT] Rd , [-] [||] Ra , Sc`
- `fadd__RRR_RR` — SIDL `FADD_Rb` — `[.FTZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] Rc`
- `fadd__RRU_RU` — SIDL `FADD_URc` — `[.FTZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] URc`

### FCHK (5 classes)

- `fchk__RCR_RC` — SIDL `FCHK_C` — `[.ChkMode] Pu , [-] [||] Ra , [-] [||] c[bank][addr]`
- `fchk__RCxR_RCx` — SIDL `FCHK_CXb` — `[.ChkMode] Pu , [-] [||] Ra , [-] [||] c[bank][addr]`
- `fchk__RIR_RI` — SIDL `FCHK_Imm` — `[.ChkMode] Pu , [-] [||] Ra , Sb`
- `fchk__RRR_RR` — SIDL `FCHK_Rb` — `[.ChkMode] Pu , [-] [||] Ra , [-] [||] Rb`
- `fchk__RUR_RU` — SIDL `FCHK_URb` — `[.ChkMode] Pu , [-] [||] Ra , [-] [||] URb`

### FFMA (9 classes)

- `ffma__RCR_RCR` — SIDL `FFMA_c_Rc` — `[.FMZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] c[bank][addr] , [-] [||] Rc`
- `ffma__RCxR_RCxR` — SIDL `FFMA_CXb_Rc` — `[.FMZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] c[bank][addr] , [-] [||] Rc`
- `ffma__RIR_RIR` — SIDL `FFMA_Imm_Rc` — `[.FMZ] [.Round1] [.SAT] Rd , [-] [||] Ra , Sb , [-] [||] Rc`
- `ffma__RRC_RRC` — SIDL `FFMA_Rb_c` — `[.FMZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] Rb , [-] [||] c[bank][addr]`
- `ffma__RRCx_RRCx` — SIDL `FFMA_Rb_CXc` — `[.FMZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] Rb , [-] [||] c[bank][addr]`
- `ffma__RRI_RRI` — SIDL `FFMA_Rb_Imm` — `[.FMZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] Rb , Sc`
- `ffma__RRR_RRR` — SIDL `FFMA_Rb_Rc` — `[.FMZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] Rb , [-] [||] Rc`
- `ffma__RRU_RRU` — SIDL `FFMA_Rb_URc` — `[.FMZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] Rb , [-] [||] URc`
- `ffma__RUR_RUR` — SIDL `FFMA_URb_Rc` — `[.FMZ] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] URb , [-] [||] Rc`

### FMNMX (5 classes)

- `fmnmx__RCR_RCR` — SIDL `FMNMX_C` — `[.FTZ] Rd , [-] [||] Ra , [-] [||] c[bank][addr] , [!]Pp`
- `fmnmx__RCxR_RCxR` — SIDL `FMNMX_CXb` — `[.FTZ] Rd , [-] [||] Ra , [-] [||] c[bank][addr] , [!]Pp`
- `fmnmx__RIR_RIR` — SIDL `FMNMX_Imm` — `[.FTZ] Rd , [-] [||] Ra , Sb , [!]Pp`
- `fmnmx__RRR_RRR` — SIDL `FMNMX_Rb` — `[.FTZ] Rd , [-] [||] Ra , [-] [||] Rb , [!]Pp`
- `fmnmx__RUR_RUR` — SIDL `FMNMX_URb` — `[.FTZ] Rd , [-] [||] Ra , [-] [||] URb , [!]Pp`

### FMUL (5 classes)

- `fmul__RCR_RC` — SIDL `FMUL_c` — `[.FMZ] [.Scale] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] c[bank][addr]`
- `fmul__RCxR_RCx` — SIDL `FMUL_CXb` — `[.FMZ] [.Scale] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] c[bank][addr]`
- `fmul__RIR_RI` — SIDL `FMUL_Imm` — `[.FMZ] [.Scale] [.Round1] [.SAT] Rd , [-] [||] Ra , Sb`
- `fmul__RRR_RR` — SIDL `FMUL_Rb` — `[.FMZ] [.Scale] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] Rb`
- `fmul__RUR_RU` — SIDL `FMUL_URb` — `[.FMZ] [.Scale] [.Round1] [.SAT] Rd , [-] [||] Ra , [-] [||] URb`

### FSEL (5 classes)

- `fsel__RCR_RCR` — SIDL `FSEL_C` — `[.FTZ] Rd , [-] [||] Ra , [-] [||] c[bank][addr] , [!]Pp`
- `fsel__RCxR_RCxR` — SIDL `FSEL_CXb` — `[.FTZ] Rd , [-] [||] Ra , [-] [||] c[bank][addr] , [!]Pp`
- `fsel__RIR_RIR` — SIDL `FSEL_Imm` — `[.FTZ] Rd , [-] [||] Ra , Sb , [!]Pp`
- `fsel__RRR_RRR` — SIDL `FSEL_Rb` — `[.FTZ] Rd , [-] [||] Ra , [-] [||] Rb , [!]Pp`
- `fsel__RUR_RUR` — SIDL `FSEL_URb` — `[.FTZ] Rd , [-] [||] Ra , [-] [||] URb , [!]Pp`

### FSET (5 classes)

- `fset__RCR_RCR` — SIDL `FSET_C` — `[.BFONLY] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra , [-] [||] c[bank][addr] , [!]Pp`
- `fset__RCxR_RCxR` — SIDL `FSET_CXb` — `[.BFONLY] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra , [-] [||] c[bank][addr] , [!]Pp`
- `fset__RIR_RIR` — SIDL `FSET_Imm` — `[.BFONLY] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra , Sb , [!]Pp`
- `fset__RRR_RRR` — SIDL `FSET_Rb` — `[.BFONLY] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra , [-] [||] Rb , [!]Pp`
- `fset__RUR_RUR` — SIDL `FSET_URb` — `[.BFONLY] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra , [-] [||] URb , [!]Pp`

### FSETP (5 classes)

- `fsetp__RCR_RCR` — SIDL `FSETP_C` — `[.FCMP] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra , [-] [||] c[bank][addr] , [!]Pp`
- `fsetp__RCxR_RCxR` — SIDL `FSETP_CXb` — `[.FCMP] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra , [-] [||] c[bank][addr] , [!]Pp`
- `fsetp__RIR_RIR` — SIDL `FSETP_Imm` — `[.FCMP] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra , Sb , [!]Pp`
- `fsetp__RRR_RRR` — SIDL `FSETP_Rb` — `[.FCMP] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra , [-] [||] Rb , [!]Pp`
- `fsetp__RUR_RUR` — SIDL `FSETP_URb` — `[.FCMP] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra , [-] [||] URb , [!]Pp`

### FSWZADD (1 classes)

- `fswzadd_` — SIDL `-` — `[.FTZ] [.Round1] [.NDV] Rd , Ra , Rc , NP:npCtrl`

### MUFU (10 classes)

- `mufu__RCR_RC` — SIDL `MUFU_c` — `[.MUFU_OP] Rd , [-] [||] c[bank][addr]`
- `mufu__RCxR_RCx` — SIDL `MUFU_CXb` — `[.MUFU_OP] Rd , [-] [||] c[bank][addr]`
- `mufu__RIR_RI` — SIDL `MUFU_Imm` — `[.MUFU_OP] Rd , Sb`
- `mufu__RRR_RR` — SIDL `MUFU_Rb` — `[.MUFU_OP] Rd , [-] [||] Rb`
- `mufu__RUR_RU` — SIDL `MUFU_URb` — `[.MUFU_OP] Rd , [-] [||] URb`
- `mufu_fp16__RC` — SIDL `MUFU_c` — `[.MUFUOP_COS_SIN_EX2_LG2_RCP_RSQ_SQRT_TANH] [.Float16] Rd , [-] [||] c[bank][addr] [.HSEL]`
- `mufu_fp16__RCx` — SIDL `MUFU_CXb` — `[.MUFUOP_COS_SIN_EX2_LG2_RCP_RSQ_SQRT_TANH] [.Float16] Rd , [-] [||] c[bank][addr] [.HSEL]`
- `mufu_fp16__RI` — SIDL `MUFU_Imm` — `[.MUFUOP_COS_SIN_EX2_LG2_RCP_RSQ_SQRT_TANH] [.Float16] Rd , Sb`
- `mufu_fp16__RR` — SIDL `MUFU_Rb` — `[.MUFUOP_COS_SIN_EX2_LG2_RCP_RSQ_SQRT_TANH] [.Float16] Rd , [-] [||] Rb [.HSEL]`
- `mufu_fp16__RU` — SIDL `MUFU_URb` — `[.MUFUOP_COS_SIN_EX2_LG2_RCP_RSQ_SQRT_TANH] [.Float16] Rd , [-] [||] URb [.HSEL]`

### HADD2 (5 classes)

- `hadd2__RC` — SIDL `HADD2_c` — `[.OFMT] [.FTZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ]`
- `hadd2__RCx` — SIDL `HADD2_CXb` — `[.OFMT] [.FTZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ]`
- `hadd2__RI` — SIDL `HADD2_Imm` — `[.OFMT] [.FTZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , Sc , Sc1`
- `hadd2__RR` — SIDL `HADD2_Rb` — `[.OFMT] [.FTZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] Rc [.ISWZ]`
- `hadd2__RU` — SIDL `HADD2_URb` — `[.OFMT] [.FTZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] URc [.ISWZ]`

### HFMA2 (9 classes)

- `hfma2__RCR` — SIDL `HFMA2_c_Rc` — `[.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ] , [-] [||] Rc [.ISWZ]`
- `hfma2__RCxR` — SIDL `HFMA2_CXb_Rc` — `[.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ] , [-] [||] Rc [.ISWZ]`
- `hfma2__RIR` — SIDL `HFMA2_Imm_Rc` — `[.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , Sb , Sb1 , [-] [||] Rc [.ISWZ]`
- `hfma2__RRC` — SIDL `HFMA2_Rb_c` — `[.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] Rb [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ]`
- `hfma2__RRCx` — SIDL `HFMA2_Rb_CXc` — `[.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] Rb [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ]`
- `hfma2__RRI` — SIDL `HFMA2_Rb_Imm` — `[.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] Rb [.ISWZ] , Sc , Sc1`
- `hfma2__RRR` — SIDL `HFMA2_Rb_Rc` — `[.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] Rb [.ISWZ] , [-] [||] Rc [.ISWZ]`
- `hfma2__RRU` — SIDL `HFMA2_Rb_URc` — `[.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] Rb [.ISWZ] , [-] [||] URc [.ISWZ]`
- `hfma2__RUR` — SIDL `HFMA2_URb_Rc` — `[.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] URb [.ISWZ] , [-] [||] Rc [.ISWZ]`

### HMMA (3 classes)

- `hmma__884_f16_f16` — SIDL `HMMA_Rb_Rc` — `[.ONLY884] [.F16ONLY_hmma] [.F16ONLY_hmma] [.STEP_STEP0_STEP1] [.SATFINITE] Rd , [-] Ra [.TNSPA] , [-] Rb [.TNSPA] , Rc`
- `hmma__884_f32` — SIDL `HMMA_Rb_Rc` — `[.ONLY884] [.F32ONLY_hmma] [.FloatNo64] [.STEPS] [.SATFINITE] Rd , [-] Ra [.TNSPA] , [-] Rb [.TNSPA] , Rc`
- `hmma_x8_` — SIDL `HMMAx8_Rb_Rc` — `[.SIZE_HMMA_X8] [.FloatNo64] [.ALTFMT] [.SATFINITE] Rd , [-] Ra , [-] Rb , Rc`

### HMUL2 (5 classes)

- `hmul2__RC` — SIDL `HMUL2_c` — `[.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ]`
- `hmul2__RCx` — SIDL `HMUL2_CXb` — `[.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ]`
- `hmul2__RI` — SIDL `HMUL2_Imm` — `[.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , Sb , Sb1`
- `hmul2__RR` — SIDL `HMUL2_Rb` — `[.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] Rb [.ISWZ]`
- `hmul2__RU` — SIDL `HMUL2_URb` — `[.OFMT] [.FMZ] [.SAT] Rd , [-] [||] Ra [.ISWZ] , [-] [||] URb [.ISWZ]`

### HSET2 (5 classes)

- `hset2__RC` — SIDL `HSET2_c` — `[.BVal] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ] , [!]Pp`
- `hset2__RCx` — SIDL `HSET2_CXb` — `[.BVal] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ] , [!]Pp`
- `hset2__RI` — SIDL `HSET2_Imm` — `[.BVal] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra [.ISWZ] , Sc , Sc1 , [!]Pp`
- `hset2__RR` — SIDL `HSET2_Rb` — `[.BVal] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra [.ISWZ] , [-] [||] Rc [.ISWZ] , [!]Pp`
- `hset2__RU` — SIDL `HSET2_URb` — `[.BVal] [.FCMP] [.FTZ] [.Bop] Rd , [-] [||] Ra [.ISWZ] , [-] [||] URc [.ISWZ] , [!]Pp`

### HSETP2 (5 classes)

- `hsetp2__RC` — SIDL `HSETP2_c` — `[.FCMP] [.H_AND] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ] , [!]Pp`
- `hsetp2__RCx` — SIDL `HSETP2_CXb` — `[.FCMP] [.H_AND] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra [.ISWZ] , [-] [||] c[bank][addr] [.ISWZ] , [!]Pp`
- `hsetp2__RI` — SIDL `HSETP2_Imm` — `[.FCMP] [.H_AND] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra [.ISWZ] , Sc , Sc1 , [!]Pp`
- `hsetp2__RR` — SIDL `HSETP2_Rb` — `[.FCMP] [.H_AND] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra [.ISWZ] , [-] [||] Rc [.ISWZ] , [!]Pp`
- `hsetp2__RU` — SIDL `HSETP2_URb` — `[.FCMP] [.H_AND] [.FTZ] [.Bop] Pu , Pv , [-] [||] Ra [.ISWZ] , [-] [||] URc [.ISWZ] , [!]Pp`

### DADD (5 classes)

- `dadd__RRC_RC` — SIDL `DADD_c` — `[.Round1] Rd , [-] [||] Ra , [-] [||] c[bank][addr]`
- `dadd__RRCx_RCx` — SIDL `DADD_CXc` — `[.Round1] Rd , [-] [||] Ra , [-] [||] c[bank][addr]`
- `dadd__RRR_RR` — SIDL `DADD_Rc` — `[.Round1] Rd , [-] [||] Ra , [-] [||] Rc`
- `dadd__RRU_RU` — SIDL `DADD_URc` — `[.Round1] Rd , [-] [||] Ra , [-] [||] URc`
- `dadd__RRsI_RI` — SIDL `DADD_Imm` — `[.Round1] Rd , [-] [||] Ra , Sc`

### DFMA (9 classes)

- `dfma__RCR_RCR` — SIDL `DFMA_C_Rc` — `[.Round1] Rd , [-] [||] Ra , [-] [||] c[bank][addr] , [-] [||] Rc`
- `dfma__RCxR_RCxR` — SIDL `DFMA_CXb_Rc` — `[.Round1] Rd , [-] [||] Ra , [-] [||] c[bank][addr] , [-] [||] Rc`
- `dfma__RRC_RRC` — SIDL `DFMA_Rb_C` — `[.Round1] Rd , [-] [||] Ra , [-] [||] Rb , [-] [||] c[bank][addr]`
- `dfma__RRCx_RRCx` — SIDL `DFMA_Rb_CXc` — `[.Round1] Rd , [-] [||] Ra , [-] [||] Rb , [-] [||] c[bank][addr]`
- `dfma__RRR_RRR` — SIDL `DFMA_Rb_Rc` — `[.Round1] Rd , [-] [||] Ra , [-] [||] Rb , [-] [||] Rc`
- `dfma__RRU_RRU` — SIDL `DFMA_Rb_URc` — `[.Round1] Rd , [-] [||] Ra , [-] [||] Rb , [-] [||] URc`
- `dfma__RRsI_RRI` — SIDL `DFMA_Rb_Imm` — `[.Round1] Rd , [-] [||] Ra , [-] [||] Rb , Sc`
- `dfma__RUR_RUR` — SIDL `DFMA_URb_Rc` — `[.Round1] Rd , [-] [||] Ra , [-] [||] URb , [-] [||] Rc`
- `dfma__RsIR_RIR` — SIDL `DFMA_Imm_Rc` — `[.Round1] Rd , [-] [||] Ra , Sb , [-] [||] Rc`

### DMUL (5 classes)

- `dmul__RCR_RC` — SIDL `DMUL_c` — `[.Round1] Rd , [-] [||] Ra , [-] [||] c[bank][addr]`
- `dmul__RCxR_RCx` — SIDL `DMUL_CXb` — `[.Round1] Rd , [-] [||] Ra , [-] [||] c[bank][addr]`
- `dmul__RRR_RR` — SIDL `DMUL_Rb` — `[.Round1] Rd , [-] [||] Ra , [-] [||] Rb`
- `dmul__RUR_RU` — SIDL `DMUL_URb` — `[.Round1] Rd , [-] [||] Ra , [-] [||] URb`
- `dmul__RsIR_RI` — SIDL `DMUL_Imm` — `[.Round1] Rd , [-] [||] Ra , Sb`

### DSETP (5 classes)

- `dsetp__RRC_RC` — SIDL `DSETP_c` — `[.DSETP_FCMP] [.Bop] Pu , Pv , [-] [||] Ra , [-] [||] c[bank][addr] , [!]Pp`
- `dsetp__RRCx_RCx` — SIDL `DSETP_CXc` — `[.DSETP_FCMP] [.Bop] Pu , Pv , [-] [||] Ra , [-] [||] c[bank][addr] , [!]Pp`
- `dsetp__RRR_RR` — SIDL `DSETP_Rc` — `[.DSETP_FCMP] [.Bop] Pu , Pv , [-] [||] Ra , [-] [||] Rc , [!]Pp`
- `dsetp__RRU_RU` — SIDL `DSETP_URc` — `[.DSETP_FCMP] [.Bop] Pu , Pv , [-] [||] Ra , [-] [||] URc , [!]Pp`
- `dsetp__RRsI_RI` — SIDL `DSETP_Imm` — `[.DSETP_FCMP] [.Bop] Pu , Pv , [-] [||] Ra , Sc , [!]Pp`

### BMMA (1 classes)

- `bmma_88128_` — SIDL `BMMA_Rb_Rc` — `[.ONLY88128] [.XORONLY] [.POPCONLY] Rd , Ra [.ROWONLY] , Rb [.COLONLY] , Rc`

### BMSK (5 classes)

- `bmsk__RCR_RCR` — SIDL `BMSK_C` — `[.CWMode] Rd , Ra , c[bank][addr]`
- `bmsk__RCxR_RCxR` — SIDL `BMSK_CXb` — `[.CWMode] Rd , Ra , c[bank][addr]`
- `bmsk__RRR_RRR` — SIDL `BMSK_Rb` — `[.CWMode] Rd , Ra , Rb`
- `bmsk__RUR_RUR` — SIDL `BMSK_URb` — `[.CWMode] Rd , Ra , URb`
- `bmsk__RuIR_RIR` — SIDL `BMSK_Imm` — `[.CWMode] Rd , Ra , Sb`

### BREV (5 classes)

- `brev__RCR_RCR` — SIDL `BREV_C` — `Rd , c[bank][addr]`
- `brev__RCxR_RCxR` — SIDL `BREV_CXb` — `Rd , c[bank][addr]`
- `brev__RRR_RRR` — SIDL `BREV_Rb` — `Rd , Rb`
- `brev__RUR_RUR` — SIDL `BREV_URb` — `Rd , URb`
- `brev__RuIR_RIR` — SIDL `BREV_Imm` — `Rd , Sb`

### FLO (5 classes)

- `flo__RCR_RCR` — SIDL `FLO_C` — `[.FMT] [.SH] Rd , Pu , [~] c[bank][addr]`
- `flo__RCxR_RCxR` — SIDL `FLO_CXb` — `[.FMT] [.SH] Rd , Pu , [~] c[bank][addr]`
- `flo__RRR_RRR` — SIDL `FLO_Rb` — `[.FMT] [.SH] Rd , Pu , [~] Rb`
- `flo__RUR_RUR` — SIDL `FLO_URb` — `[.FMT] [.SH] Rd , Pu , [~] URb`
- `flo__RuIR_RIR` — SIDL `FLO_Imm` — `[.FMT] [.SH] Rd , Pu , Sb`

### IABS (5 classes)

- `iabs__RCR_C` — SIDL `IABS_C` — `Rd , c[bank][addr]`
- `iabs__RCxR_Cx` — SIDL `IABS_CXb` — `Rd , c[bank][addr]`
- `iabs__RRR_R` — SIDL `IABS_Rb` — `Rd , Rb`
- `iabs__RUR_UR` — SIDL `IABS_URb` — `Rd , URb`
- `iabs__RsIR_I` — SIDL `IABS_Imm` — `Rd , Sb`

### IADD3 (10 classes)

- `iadd3_imm__RsIR_RIR` — SIDL `IADD3_Imm` — `Rd , Pu , Pv , [-] Ra , Sb , [-] Rc`
- `iadd3_noimm__RCR_RCR` — SIDL `IADD3_C` — `Rd , Pu , Pv , [-] Ra , [-] c[bank][addr] , [-] Rc`
- `iadd3_noimm__RCxR_RCxR` — SIDL `IADD3_CXb` — `Rd , Pu , Pv , [-] Ra , [-] c[bank][addr] , [-] Rc`
- `iadd3_noimm__RRR_RRR` — SIDL `IADD3_Rb` — `Rd , Pu , Pv , [-] Ra , [-] Rb , [-] Rc`
- `iadd3_noimm__RUR_RUR` — SIDL `IADD3_URb` — `Rd , Pu , Pv , [-] Ra , [-] URb , [-] Rc`
- `iadd3_x_imm__RIR_RIR` — SIDL `IADD3_Imm` — `[.XONLY] Rd , Pu , Pv , [~] Ra , Sb , [~] Rc , [!]Pp , [!]Pq`
- `iadd3_x_noimm__RCR_RCR` — SIDL `IADD3_C` — `[.XONLY] Rd , Pu , Pv , [~] Ra , [~] c[bank][addr] , [~] Rc , [!]Pp , [!]Pq`
- `iadd3_x_noimm__RCxR_RCxR` — SIDL `IADD3_CXb` — `[.XONLY] Rd , Pu , Pv , [~] Ra , [~] c[bank][addr] , [~] Rc , [!]Pp , [!]Pq`
- `iadd3_x_noimm__RRR_RRR` — SIDL `IADD3_Rb` — `[.XONLY] Rd , Pu , Pv , [~] Ra , [~] Rb , [~] Rc , [!]Pp , [!]Pq`
- `iadd3_x_noimm__RUR_RUR` — SIDL `IADD3_URb` — `[.XONLY] Rd , Pu , Pv , [~] Ra , [~] URb , [~] Rc , [!]Pp , [!]Pq`

### IDP (8 classes)

- `idp_2a__C` — SIDL `IDP_C` — `[.MODE_2ALO_2AHI] [.SRCFMT16A] [.SRCFMT_U8_S8] Rd , Ra , c[bank][addr] , [-] Rc`
- `idp_2a__CXb` — SIDL `IDP_CXb` — `[.MODE_2ALO_2AHI] [.SRCFMT16A] [.SRCFMT_U8_S8] Rd , Ra , c[bank][addr] , [-] Rc`
- `idp_2a__R` — SIDL `IDP_Rb` — `[.MODE_2ALO_2AHI] [.SRCFMT16A] [.SRCFMT_U8_S8] Rd , Ra , Rb , [-] Rc`
- `idp_2a__URb` — SIDL `IDP_URb` — `[.MODE_2ALO_2AHI] [.SRCFMT16A] [.SRCFMT_U8_S8] Rd , Ra , URb , [-] Rc`
- `idp_4a__C` — SIDL `IDP_C` — `[.ONLY4A] [.SRCFMT_U8_S8] [.SRCFMT_U8_S8] Rd , Ra , c[bank][addr] , [-] Rc`
- `idp_4a__CXb` — SIDL `IDP_CXb` — `[.ONLY4A] [.SRCFMT_U8_S8] [.SRCFMT_U8_S8] Rd , Ra , c[bank][addr] , [-] Rc`
- `idp_4a__R` — SIDL `IDP_Rb` — `[.ONLY4A] [.SRCFMT_U8_S8] [.SRCFMT_U8_S8] Rd , Ra , Rb , [-] Rc`
- `idp_4a__URb` — SIDL `IDP_URb` — `[.ONLY4A] [.SRCFMT_U8_S8] [.SRCFMT_U8_S8] Rd , Ra , URb , [-] Rc`

### IMAD (50 classes)

- `imad__RCR_RCR` — SIDL `IMAD_C_Rc` — `[.LOOnly] [.FMT] Rd , Ra , c[bank][addr] , [-] Rc`
- `imad__RCxR_RCxR` — SIDL `IMAD_CXb_Rc` — `[.LOOnly] [.FMT] Rd , Ra , c[bank][addr] , [-] Rc`
- `imad__RRC_RRC` — SIDL `IMAD_Rb_C` — `[.LOOnly] [.FMT] Rd , Ra , Rb , [-] c[bank][addr]`
- `imad__RRCx_RRCx` — SIDL `IMAD_Rb_CXc` — `[.LOOnly] [.FMT] Rd , Ra , Rb , [-] c[bank][addr]`
- `imad__RRR_RRR` — SIDL `IMAD_Rb_Rc` — `[.LOOnly] [.FMT] Rd , Ra , Rb , [-] Rc`
- `imad__RRU_RRU` — SIDL `IMAD_Rb_URc` — `[.LOOnly] [.FMT] Rd , Ra , Rb , [-] URc`
- `imad__RRsI_RRI` — SIDL `IMAD_Rb_Imm` — `[.LOOnly] [.FMT] Rd , Ra , Rb , Sc`
- `imad__RUR_RUR` — SIDL `IMAD_URb_Rc` — `[.LOOnly] [.FMT] Rd , Ra , URb , [-] Rc`
- `imad__RsIR_RIR` — SIDL `IMAD_Imm_Rc` — `[.LOOnly] [.FMT] Rd , Ra , Sb , [-] Rc`
- `imad_hi__RCR_RCR` — SIDL `IMAD_HI_C_Rc` — `[.HIONLY] [.FMT] Rd , Pu , Ra , c[bank][addr] , [-] Rc`
- `imad_hi__RCxR_RCxR` — SIDL `IMAD_HI_CXb_Rc` — `[.HIONLY] [.FMT] Rd , Pu , Ra , c[bank][addr] , [-] Rc`
- `imad_hi__RRC_RRC` — SIDL `IMAD_HI_Rb_C` — `[.HIONLY] [.FMT] Rd , Pu , Ra , Rb , [-] c[bank][addr]`
- `imad_hi__RRCx_RRCx` — SIDL `IMAD_HI_Rb_CXc` — `[.HIONLY] [.FMT] Rd , Pu , Ra , Rb , [-] c[bank][addr]`
- `imad_hi__RRR_RRR` — SIDL `IMAD_HI_Rb_Rc` — `[.HIONLY] [.FMT] Rd , Pu , Ra , Rb , [-] Rc`
- `imad_hi__RRU_RRU` — SIDL `IMAD_HI_Rb_URc` — `[.HIONLY] [.FMT] Rd , Pu , Ra , Rb , [-] URc`
- `imad_hi__RUR_RUR` — SIDL `IMAD_HI_URb_Rc` — `[.HIONLY] [.FMT] Rd , Pu , Ra , URb , [-] Rc`
- `imad_hi__RsIR_RIR` — SIDL `IMAD_HI_Imm_Rc` — `[.HIONLY] [.FMT] Rd , Pu , Ra , Sb , [-] Rc`
- `imad_hi_x__RCR_RCR` — SIDL `IMAD_HI_C_Rc` — `[.HIONLY] [.FMT] [.XONLY] Rd , Pu , Ra , c[bank][addr] , [~] Rc , [!]Pp`
- `imad_hi_x__RCxR_RCxR` — SIDL `IMAD_HI_CXb_Rc` — `[.HIONLY] [.FMT] [.XONLY] Rd , Pu , Ra , c[bank][addr] , [~] Rc , [!]Pp`
- `imad_hi_x__RRC_RRC` — SIDL `IMAD_HI_Rb_C` — `[.HIONLY] [.FMT] [.XONLY] Rd , Pu , Ra , Rb , [~] c[bank][addr] , [!]Pp`
- `imad_hi_x__RRCx_RRCx` — SIDL `IMAD_HI_Rb_CXc` — `[.HIONLY] [.FMT] [.XONLY] Rd , Pu , Ra , Rb , [~] c[bank][addr] , [!]Pp`
- `imad_hi_x__RRR_RRR` — SIDL `IMAD_HI_Rb_Rc` — `[.HIONLY] [.FMT] [.XONLY] Rd , Pu , Ra , Rb , [~] Rc , [!]Pp`
- `imad_hi_x__RRU_RRU` — SIDL `IMAD_HI_Rb_URc` — `[.HIONLY] [.FMT] [.XONLY] Rd , Pu , Ra , Rb , [~] URc , [!]Pp`
- `imad_hi_x__RUR_RUR` — SIDL `IMAD_HI_URb_Rc` — `[.HIONLY] [.FMT] [.XONLY] Rd , Pu , Ra , URb , [~] Rc , [!]Pp`
- `imad_hi_x__RsIR_RIR` — SIDL `IMAD_HI_Imm_Rc` — `[.HIONLY] [.FMT] [.XONLY] Rd , Pu , Ra , Sb , [~] Rc , [!]Pp`
- `imad_wide__RCR_RCR` — SIDL `IMAD_WIDE_C_Rc` — `[.WIDEONLY] [.FMT] Rd , Pu , Ra , c[bank][addr] , [-] Rc`
- `imad_wide__RCxR_RCxR` — SIDL `IMAD_WIDE_CXb_Rc` — `[.WIDEONLY] [.FMT] Rd , Pu , Ra , c[bank][addr] , [-] Rc`
- `imad_wide__RRC_RRC` — SIDL `IMAD_WIDE_Rb_C` — `[.WIDEONLY] [.FMT] Rd , Pu , Ra , Rb , [-] c[bank][addr]`
- `imad_wide__RRCx_RRCx` — SIDL `IMAD_WIDE_Rb_CXc` — `[.WIDEONLY] [.FMT] Rd , Pu , Ra , Rb , [-] c[bank][addr]`
- `imad_wide__RRR_RRR` — SIDL `IMAD_WIDE_Rb_Rc` — `[.WIDEONLY] [.FMT] Rd , Pu , Ra , Rb , [-] Rc`
- `imad_wide__RRU_RRU` — SIDL `IMAD_WIDE_Rb_URc` — `[.WIDEONLY] [.FMT] Rd , Pu , Ra , Rb , [-] URc`
- `imad_wide__RUR_RUR` — SIDL `IMAD_WIDE_URb_Rc` — `[.WIDEONLY] [.FMT] Rd , Pu , Ra , URb , [-] Rc`
- `imad_wide__RsIR_RIR` — SIDL `IMAD_WIDE_Imm_Rc` — `[.WIDEONLY] [.FMT] Rd , Pu , Ra , Sb , [-] Rc`
- `imad_wide_x__RCR_RCR` — SIDL `IMAD_WIDE_C_Rc` — `[.WIDEONLY] [.FMT] [.XONLY] Rd , Pu , Ra , c[bank][addr] , [~] Rc , [!]Pp`
- `imad_wide_x__RCxR_RCxR` — SIDL `IMAD_WIDE_CXb_Rc` — `[.WIDEONLY] [.FMT] [.XONLY] Rd , Pu , Ra , c[bank][addr] , [~] Rc , [!]Pp`
- `imad_wide_x__RRC_RRC` — SIDL `IMAD_WIDE_Rb_C` — `[.WIDEONLY] [.FMT] [.XONLY] Rd , Pu , Ra , Rb , [~] c[bank][addr] , [!]Pp`
- `imad_wide_x__RRCx_RRCx` — SIDL `IMAD_WIDE_Rb_CXc` — `[.WIDEONLY] [.FMT] [.XONLY] Rd , Pu , Ra , Rb , [~] c[bank][addr] , [!]Pp`
- `imad_wide_x__RRR_RRR` — SIDL `IMAD_WIDE_Rb_Rc` — `[.WIDEONLY] [.FMT] [.XONLY] Rd , Pu , Ra , Rb , [~] Rc , [!]Pp`
- `imad_wide_x__RRU_RRU` — SIDL `IMAD_WIDE_Rb_URc` — `[.WIDEONLY] [.FMT] [.XONLY] Rd , Pu , Ra , Rb , [~] URc , [!]Pp`
- `imad_wide_x__RUR_RUR` — SIDL `IMAD_WIDE_URb_Rc` — `[.WIDEONLY] [.FMT] [.XONLY] Rd , Pu , Ra , URb , [~] Rc , [!]Pp`
- `imad_wide_x__RsIR_RIR` — SIDL `IMAD_WIDE_Imm_Rc` — `[.WIDEONLY] [.FMT] [.XONLY] Rd , Pu , Ra , Sb , [~] Rc , [!]Pp`
- `imad_x__RCR_RCR` — SIDL `IMAD_C_Rc` — `[.LOOnly] [.FMT] [.XONLY] Rd , Ra , c[bank][addr] , [~] Rc , [!]Pp`
- `imad_x__RCxR_RCxR` — SIDL `IMAD_CXb_Rc` — `[.LOOnly] [.FMT] [.XONLY] Rd , Ra , c[bank][addr] , [~] Rc , [!]Pp`
- `imad_x__RRC_RRC` — SIDL `IMAD_Rb_C` — `[.LOOnly] [.FMT] [.XONLY] Rd , Ra , Rb , [~] c[bank][addr] , [!]Pp`
- `imad_x__RRCx_RRCx` — SIDL `IMAD_Rb_CXc` — `[.LOOnly] [.FMT] [.XONLY] Rd , Ra , Rb , [~] c[bank][addr] , [!]Pp`
- `imad_x__RRR_RRR` — SIDL `IMAD_Rb_Rc` — `[.LOOnly] [.FMT] [.XONLY] Rd , Ra , Rb , [~] Rc , [!]Pp`
- `imad_x__RRU_RRU` — SIDL `IMAD_Rb_URc` — `[.LOOnly] [.FMT] [.XONLY] Rd , Ra , Rb , [~] URc , [!]Pp`
- `imad_x__RRsI_RRI` — SIDL `IMAD_Rb_Imm` — `[.LOOnly] [.FMT] [.XONLY] Rd , Ra , Rb , Sc , [!]Pp`
- `imad_x__RUR_RUR` — SIDL `IMAD_URb_Rc` — `[.LOOnly] [.FMT] [.XONLY] Rd , Ra , URb , [~] Rc , [!]Pp`
- `imad_x__RsIR_RIR` — SIDL `IMAD_Imm_Rc` — `[.LOOnly] [.FMT] [.XONLY] Rd , Ra , Sb , [~] Rc , [!]Pp`

### IMMA (2 classes)

- `imma_8816_8_8_` — SIDL `IMMA_Rb_Rc` — `[.ONLY8816] [.SRCFMT_U8_S8] [.SRCFMT_U8_S8] [.SAT] Rd , Ra [.ROWONLY] , Rb [.COLONLY] , Rc`
- `imma_8832_4_4_` — SIDL `IMMA_Rb_Rc` — `[.ONLY8832] [.SRCFMTA_U4_S4] [.SRCFMTA_U4_S4] [.SAT] Rd , Ra [.ROWONLY] , Rb [.COLONLY] , Rc`

### IMNMX (5 classes)

- `imnmx__RCR_RCR` — SIDL `IMNMX_Cb` — `[.FMT] Rd , Ra , c[bank][addr] , [!]Pp`
- `imnmx__RCxR_RCxR` — SIDL `IMNMX_CXb` — `[.FMT] Rd , Ra , c[bank][addr] , [!]Pp`
- `imnmx__RRR_RRR` — SIDL `IMNMX_Rb` — `[.FMT] Rd , Ra , Rb , [!]Pp`
- `imnmx__RUR_RUR` — SIDL `IMNMX_URb` — `[.FMT] Rd , Ra , URb , [!]Pp`
- `imnmx__RsIR_RIR` — SIDL `IMNMX_Ib` — `[.FMT] Rd , Ra , Sb , [!]Pp`

### ISETP (5 classes)

- `isetp__RCR_RCR` — SIDL `ISETP_C` — `[.ICmpAll] [.FMT] [.Bop] [.EX] Pu , Pv , Ra , c[bank][addr] , [!]Pp , [!]Pr`
- `isetp__RCxR_RCxR` — SIDL `ISETP_CXb` — `[.ICmpAll] [.FMT] [.Bop] [.EX] Pu , Pv , Ra , c[bank][addr] , [!]Pp , [!]Pr`
- `isetp__RRR_RRR` — SIDL `ISETP_Rb` — `[.ICmpAll] [.FMT] [.Bop] [.EX] Pu , Pv , Ra , Rb , [!]Pp , [!]Pr`
- `isetp__RUR_RUR` — SIDL `ISETP_URb` — `[.ICmpAll] [.FMT] [.Bop] [.EX] Pu , Pv , Ra , URb , [!]Pp , [!]Pr`
- `isetp__RsIR_RIR` — SIDL `ISETP_Imm` — `[.ICmpAll] [.FMT] [.Bop] [.EX] Pu , Pv , Ra , Sb , [!]Pp , [!]Pr`

### LEA (32 classes)

- `lea_hi_imm__RRuI_RRI` — SIDL `LEA_Rb_Imm` — `[.HIONLY_lea] Rd , Pu , [-] Ra , Rb , Sc , scaleU5`
- `lea_hi_imm__RuIR_RIR` — SIDL `LEA_Imm_Rc` — `[.HIONLY_lea] Rd , Pu , [-] Ra , Sb , Rc , scaleU5`
- `lea_hi_imm_sx32__RuIR_RIR` — SIDL `LEA_Imm_Rc` — `[.HIONLY_lea] [.SX32ONLY] Rd , Pu , [-] Ra , Sb , scaleU5`
- `lea_hi_imm_sx32_x__RuIR_RIR` — SIDL `LEA_Imm_Rc` — `[.HIONLY_lea] [.XONLY] [.SX32ONLY] Rd , Pu , [~] Ra , Sb , scaleU5 , [!]Pp`
- `lea_hi_imm_x__RRuI_RRI` — SIDL `LEA_Rb_Imm` — `[.HIONLY_lea] [.XONLY] Rd , Pu , [~] Ra , Rb , Sc , scaleU5 , [!]Pp`
- `lea_hi_imm_x__RuIR_RIR` — SIDL `LEA_Imm_Rc` — `[.HIONLY_lea] [.XONLY] Rd , Pu , [~] Ra , Sb , Rc , scaleU5 , [!]Pp`
- `lea_hi_noimm__RCR_RCR` — SIDL `LEA_C_Rc` — `[.HIONLY_lea] Rd , Pu , [-] Ra , [-] c[bank][addr] , Rc , scaleU5`
- `lea_hi_noimm__RCxR_RCxR` — SIDL `LEA_CXb_Rc` — `[.HIONLY_lea] Rd , Pu , [-] Ra , [-] c[bank][addr] , Rc , scaleU5`
- `lea_hi_noimm__RRR_RRR` — SIDL `LEA_Rb_Rc` — `[.HIONLY_lea] Rd , Pu , [-] Ra , [-] Rb , Rc , scaleU5`
- `lea_hi_noimm__RUR_RUR` — SIDL `LEA_URb_Rc` — `[.HIONLY_lea] Rd , Pu , [-] Ra , [-] URb , Rc , scaleU5`
- `lea_hi_noimm_sx32__RCR_RCR` — SIDL `LEA_C_Rc` — `[.HIONLY_lea] [.SX32ONLY] Rd , Pu , [-] Ra , [-] c[bank][addr] , scaleU5`
- `lea_hi_noimm_sx32__RCxR_RCxR` — SIDL `LEA_CXb_Rc` — `[.HIONLY_lea] [.SX32ONLY] Rd , Pu , [-] Ra , [-] c[bank][addr] , scaleU5`
- `lea_hi_noimm_sx32__RRR_RRR` — SIDL `LEA_Rb_Rc` — `[.HIONLY_lea] [.SX32ONLY] Rd , Pu , [-] Ra , [-] Rb , scaleU5`
- `lea_hi_noimm_sx32__RUR_RUR` — SIDL `LEA_URb_Rc` — `[.HIONLY_lea] [.SX32ONLY] Rd , Pu , [-] Ra , [-] URb , scaleU5`
- `lea_hi_noimm_sx32_x__RCR_RCR` — SIDL `LEA_C_Rc` — `[.HIONLY_lea] [.XONLY] [.SX32ONLY] Rd , Pu , [~] Ra , [~] c[bank][addr] , scaleU5 , [!]Pp`
- `lea_hi_noimm_sx32_x__RCxR_RCxR` — SIDL `LEA_CXb_Rc` — `[.HIONLY_lea] [.XONLY] [.SX32ONLY] Rd , Pu , [~] Ra , [~] c[bank][addr] , scaleU5 , [!]Pp`
- `lea_hi_noimm_sx32_x__RRR_RRR` — SIDL `LEA_Rb_Rc` — `[.HIONLY_lea] [.XONLY] [.SX32ONLY] Rd , Pu , [~] Ra , [~] Rb , scaleU5 , [!]Pp`
- `lea_hi_noimm_sx32_x__RUR_RUR` — SIDL `LEA_URb_Rc` — `[.HIONLY_lea] [.XONLY] [.SX32ONLY] Rd , Pu , [~] Ra , [~] URb , scaleU5 , [!]Pp`
- `lea_hi_noimm_x__RCR_RCR` — SIDL `LEA_C_Rc` — `[.HIONLY_lea] [.XONLY] Rd , Pu , [~] Ra , [~] c[bank][addr] , Rc , scaleU5 , [!]Pp`
- `lea_hi_noimm_x__RCxR_RCxR` — SIDL `LEA_CXb_Rc` — `[.HIONLY_lea] [.XONLY] Rd , Pu , [~] Ra , [~] c[bank][addr] , Rc , scaleU5 , [!]Pp`
- `lea_hi_noimm_x__RRR_RRR` — SIDL `LEA_Rb_Rc` — `[.HIONLY_lea] [.XONLY] Rd , Pu , [~] Ra , [~] Rb , Rc , scaleU5 , [!]Pp`
- `lea_hi_noimm_x__RUR_RUR` — SIDL `LEA_URb_Rc` — `[.HIONLY_lea] [.XONLY] Rd , Pu , [~] Ra , [~] URb , Rc , scaleU5 , [!]Pp`
- `lea_lo_imm__RuIR_RIR` — SIDL `LEA_Imm_Rc` — `[.LOOnly] Rd , Pu , [-] Ra , Sb , scaleU5`
- `lea_lo_imm_x__RuIR_RIR` — SIDL `LEA_Imm_Rc` — `[.LOOnly] [.XONLY] Rd , Pu , [~] Ra , Sb , scaleU5 , [!]Pp`
- `lea_lo_noimm__RCR_RCR` — SIDL `LEA_C_Rc` — `[.LOOnly] Rd , Pu , [-] Ra , [-] c[bank][addr] , scaleU5`
- `lea_lo_noimm__RCxR_RCxR` — SIDL `LEA_CXb_Rc` — `[.LOOnly] Rd , Pu , [-] Ra , [-] c[bank][addr] , scaleU5`
- `lea_lo_noimm__RRR_RRR` — SIDL `LEA_Rb_Rc` — `[.LOOnly] Rd , Pu , [-] Ra , [-] Rb , scaleU5`
- `lea_lo_noimm__RUR_RUR` — SIDL `LEA_URb_Rc` — `[.LOOnly] Rd , Pu , [-] Ra , [-] URb , scaleU5`
- `lea_lo_noimm_x__RCR_RCR` — SIDL `LEA_C_Rc` — `[.LOOnly] [.XONLY] Rd , Pu , [~] Ra , [~] c[bank][addr] , scaleU5 , [!]Pp`
- `lea_lo_noimm_x__RCxR_RCxR` — SIDL `LEA_CXb_Rc` — `[.LOOnly] [.XONLY] Rd , Pu , [~] Ra , [~] c[bank][addr] , scaleU5 , [!]Pp`
- `lea_lo_noimm_x__RRR_RRR` — SIDL `LEA_Rb_Rc` — `[.LOOnly] [.XONLY] Rd , Pu , [~] Ra , [~] Rb , scaleU5 , [!]Pp`
- `lea_lo_noimm_x__RUR_RUR` — SIDL `LEA_URb_Rc` — `[.LOOnly] [.XONLY] Rd , Pu , [~] Ra , [~] URb , scaleU5 , [!]Pp`

### LOP3 (5 classes)

- `lop3_lut__RCR_RCR` — SIDL `LOP3_C` — `[.LUTOnly] [.LOP_POP] Pu , Rd , Ra , c[bank][addr] , Rc , imm8 , [!]Pp`
- `lop3_lut__RCxR_RCxR` — SIDL `LOP3_CXb` — `[.LUTOnly] [.LOP_POP] Pu , Rd , Ra , c[bank][addr] , Rc , imm8 , [!]Pp`
- `lop3_lut__RRR_RRR` — SIDL `LOP3_Rb` — `[.LUTOnly] [.LOP_POP] Pu , Rd , Ra , Rb , Rc , imm8 , [!]Pp`
- `lop3_lut__RUR_RUR` — SIDL `LOP3_URb` — `[.LUTOnly] [.LOP_POP] Pu , Rd , Ra , URb , Rc , imm8 , [!]Pp`
- `lop3_lut__RuIR_RIR` — SIDL `LOP3_Imm` — `[.LUTOnly] [.LOP_POP] Pu , Rd , Ra , Sb , Rc , imm8 , [!]Pp`

### POPC (5 classes)

- `popc__RCR_RCR` — SIDL `POPC_C` — `Rd , [~] c[bank][addr]`
- `popc__RCxR_RCxR` — SIDL `POPC_CXb` — `Rd , [~] c[bank][addr]`
- `popc__RRR_RRR` — SIDL `POPC_Rb` — `Rd , [~] Rb`
- `popc__RUR_RUR` — SIDL `POPC_URb` — `Rd , [~] URb`
- `popc__RuIR_RIR` — SIDL `POPC_Imm` — `Rd , Sb`

### SHF (9 classes)

- `shf__RCR_RCR` — SIDL `SHF_C_Rc` — `[.SDIR] [.CWMode] [.FMT_shf] [.HILO] Rd , Ra , c[bank][addr] , Rc`
- `shf__RCxR_RCxR` — SIDL `SHF_CXb_Rc` — `[.SDIR] [.CWMode] [.FMT_shf] [.HILO] Rd , Ra , c[bank][addr] , Rc`
- `shf__RRC_RRC` — SIDL `SHF_Rb_C` — `[.SDIR] [.CWMode] [.FMT_shf] [.HILO] Rd , Ra , Rb , c[bank][addr]`
- `shf__RRCx_RRCx` — SIDL `SHF_Rb_CXc` — `[.SDIR] [.CWMode] [.FMT_shf] [.HILO] Rd , Ra , Rb , c[bank][addr]`
- `shf__RRR_RRR` — SIDL `SHF_Rb_Rc` — `[.SDIR] [.CWMode] [.FMT_shf] [.HILO] Rd , Ra , Rb , Rc`
- `shf__RRU_RRU` — SIDL `SHF_Rb_URc` — `[.SDIR] [.CWMode] [.FMT_shf] [.HILO] Rd , Ra , Rb , URc`
- `shf__RRuI_RRI` — SIDL `SHF_Rb_Imm` — `[.SDIR] [.CWMode] [.FMT_shf] [.HILO] Rd , Ra , Rb , Sc`
- `shf__RUR_RUR` — SIDL `SHF_URb_Rc` — `[.SDIR] [.CWMode] [.FMT_shf] [.HILO] Rd , Ra , URb , Rc`
- `shf__RuIR_RIR` — SIDL `SHF_Imm_Rc` — `[.SDIR] [.CWMode] [.FMT_shf] [.HILO] Rd , Ra , Sb , Rc`

### VABSDIFF (9 classes)

- `vabsdiff__RCR_RCR` — SIDL `VABSDIFF_C_Rc` — `[.FMT] Rd , Pu , Ra , c[bank][addr] , Rc`
- `vabsdiff__RCxR_RCxR` — SIDL `VABSDIFF_CXb_Rc` — `[.FMT] Rd , Pu , Ra , c[bank][addr] , Rc`
- `vabsdiff__RRC_RRC` — SIDL `VABSDIFF_Rb_C` — `[.FMT] Rd , Pu , Ra , Rb , c[bank][addr]`
- `vabsdiff__RRCx_RRCx` — SIDL `VABSDIFF_Rb_CXc` — `[.FMT] Rd , Pu , Ra , Rb , c[bank][addr]`
- `vabsdiff__RRR_RRR` — SIDL `VABSDIFF_Rb_Rc` — `[.FMT] Rd , Pu , Ra , Rb , Rc`
- `vabsdiff__RRU_RRU` — SIDL `VABSDIFF_Rb_URc` — `[.FMT] Rd , Pu , Ra , Rb , URc`
- `vabsdiff__RRuI_RRI` — SIDL `VABSDIFF_Rb_Imm` — `[.FMT] Rd , Pu , Ra , Rb , Sc`
- `vabsdiff__RUR_RUR` — SIDL `VABSDIFF_URb_Rc` — `[.FMT] Rd , Pu , Ra , URb , Rc`
- `vabsdiff__RuIR_RIR` — SIDL `VABSDIFF_Imm_Rc` — `[.FMT] Rd , Pu , Ra , Sb , Rc`

### VABSDIFF4 (9 classes)

- `vabsdiff4__RCR_RCR` — SIDL `VABSDIFF4_C_Rc` — `[.SRCFMT_U8_S8] [.VRed2] Rd , Pu , Ra , c[bank][addr] , Rc`
- `vabsdiff4__RCxR_RCxR` — SIDL `VABSDIFF4_CXb_Rc` — `[.SRCFMT_U8_S8] [.VRed2] Rd , Pu , Ra , c[bank][addr] , Rc`
- `vabsdiff4__RRC_RRC` — SIDL `VABSDIFF4_Rb_C` — `[.SRCFMT_U8_S8] [.VRed2] Rd , Pu , Ra , Rb , c[bank][addr]`
- `vabsdiff4__RRCx_RRCx` — SIDL `VABSDIFF4_Rb_CXc` — `[.SRCFMT_U8_S8] [.VRed2] Rd , Pu , Ra , Rb , c[bank][addr]`
- `vabsdiff4__RRR_RRR` — SIDL `VABSDIFF4_Rb_Rc` — `[.SRCFMT_U8_S8] [.VRed2] Rd , Pu , Ra , Rb , Rc`
- `vabsdiff4__RRU_RRU` — SIDL `VABSDIFF4_Rb_URc` — `[.SRCFMT_U8_S8] [.VRed2] Rd , Pu , Ra , Rb , URc`
- `vabsdiff4__RRuI_RRI` — SIDL `VABSDIFF4_Rb_Imm` — `[.SRCFMT_U8_S8] [.VRed2] Rd , Pu , Ra , Rb , Sc`
- `vabsdiff4__RUR_RUR` — SIDL `VABSDIFF4_URb_Rc` — `[.SRCFMT_U8_S8] [.VRed2] Rd , Pu , Ra , URb , Rc`
- `vabsdiff4__RuIR_RIR` — SIDL `VABSDIFF4_Imm_Rc` — `[.SRCFMT_U8_S8] [.VRed2] Rd , Pu , Ra , Sb , Rc`

### F2F (25 classes)

- `f2f_f32_downconvert__RCR_RCR` — SIDL `F2F_C` — `[.FTZ] [.DSTFMT_SRCFMT_F16F32_E8M7F32_BF16F32].srcfmt [.Round1] Rd , [-] [||] c[bank][addr]`
- `f2f_f32_downconvert__RCXR_RCXR` — SIDL `F2F_CXb` — `[.FTZ] [.DSTFMT_SRCFMT_F16F32_E8M7F32_BF16F32].srcfmt [.Round1] Rd , [-] [||] c[bank][addr]`
- `f2f_f32_downconvert__RIR_RIR` — SIDL `F2F_Imm` — `[.FTZ] [.DSTFMT_SRCFMT_F16F32_E8M7F32_BF16F32].srcfmt [.Round1] Rd , Sb`
- `f2f_f32_downconvert__RRR_RRR` — SIDL `F2F_R` — `[.FTZ] [.DSTFMT_SRCFMT_F16F32_E8M7F32_BF16F32].srcfmt [.Round1] Rd , [-] [||] Rb`
- `f2f_f32_downconvert__RUR_RUR` — SIDL `F2F_URb` — `[.FTZ] [.DSTFMT_SRCFMT_F16F32_E8M7F32_BF16F32].srcfmt [.Round1] Rd , [-] [||] URb`
- `f2f_f32_upconvert__RCR_RCR` — SIDL `F2F_C` — `[.FTZ] [.F32].F16ONLY:dstfmt.srcfmt [.Round1] Rd , [-] [||] c[bank][addr] [.HSEL]`
- `f2f_f32_upconvert__RCXR_RCXR` — SIDL `F2F_CXb` — `[.FTZ] [.F32].F16ONLY:dstfmt.srcfmt [.Round1] Rd , [-] [||] c[bank][addr] [.HSEL]`
- `f2f_f32_upconvert__RIR_RIR` — SIDL `F2F_Imm` — `[.FTZ] [.F32].F16ONLY:dstfmt.srcfmt [.Round1] Rd , Sb`
- `f2f_f32_upconvert__RRR_RRR` — SIDL `F2F_R` — `[.FTZ] [.F32].F16ONLY:dstfmt.srcfmt [.Round1] Rd , [-] [||] Rb [.HSEL]`
- `f2f_f32_upconvert__RUR_RUR` — SIDL `F2F_URb` — `[.FTZ] [.F32].F16ONLY:dstfmt.srcfmt [.Round1] Rd , [-] [||] URb [.HSEL]`
- `f2f_f64_downconvert__RCR_RCR` — SIDL `F2F64_C` — `[.FTZ] [.DSTFMT_SRCFMT_F16F64_F32F64].srcfmt [.Round1] Rd , [-] [||] c[bank][addr]`
- `f2f_f64_downconvert__RCXR_RCXR` — SIDL `F2F64_CXb` — `[.FTZ] [.DSTFMT_SRCFMT_F16F64_F32F64].srcfmt [.Round1] Rd , [-] [||] c[bank][addr]`
- `f2f_f64_downconvert__RIR_RIR` — SIDL `F2F64_Imm` — `[.FTZ] [.DSTFMT_SRCFMT_F16F64_F32F64].srcfmt [.Round1] Rd , Sb`
- `f2f_f64_downconvert__RRR_RRR` — SIDL `F2F64_R` — `[.FTZ] [.DSTFMT_SRCFMT_F16F64_F32F64].srcfmt [.Round1] Rd , [-] [||] Rb`
- `f2f_f64_downconvert__RUR_RUR` — SIDL `F2F64_URb` — `[.FTZ] [.DSTFMT_SRCFMT_F16F64_F32F64].srcfmt [.Round1] Rd , [-] [||] URb`
- `f2f_f64_upconvert__R_32I_R_RIR` — SIDL `F2F64_Imm` — `[.FTZ] [.F64].F32ONLY:dstfmt.srcfmt [.Round1] Rd , Sb`
- `f2f_f64_upconvert__R_C16_R_RCR` — SIDL `F2F64_C` — `[.FTZ] [.F64].F16ONLY:dstfmt.srcfmt [.Round1] Rd , [-] [||] c[bank][addr] [.HSEL]`
- `f2f_f64_upconvert__R_C32_R_RCR` — SIDL `F2F64_C` — `[.FTZ] [.F64].F32ONLY:dstfmt.srcfmt [.Round1] Rd , [-] [||] c[bank][addr]`
- `f2f_f64_upconvert__R_CX16_R_RCXR` — SIDL `F2F64_CXb` — `[.FTZ] [.F64].F16ONLY:dstfmt.srcfmt [.Round1] Rd , [-] [||] c[bank][addr] [.HSEL]`
- `f2f_f64_upconvert__R_CX32_R_RCXR` — SIDL `F2F64_CXb` — `[.FTZ] [.F64].F32ONLY:dstfmt.srcfmt [.Round1] Rd , [-] [||] c[bank][addr]`
- `f2f_f64_upconvert__R_I16_R_RIR` — SIDL `F2F64_Imm` — `[.FTZ] [.F64].F16ONLY:dstfmt.srcfmt [.Round1] Rd , Sb`
- `f2f_f64_upconvert__R_R16_R_RRR` — SIDL `F2F64_R` — `[.FTZ] [.F64].F16ONLY:dstfmt.srcfmt [.Round1] Rd , [-] [||] Rb [.HSEL]`
- `f2f_f64_upconvert__R_R32_R_RRR` — SIDL `F2F64_R` — `[.FTZ] [.F64].F32ONLY:dstfmt.srcfmt [.Round1] Rd , [-] [||] Rb`
- `f2f_f64_upconvert__R_UR16_R_RUR` — SIDL `F2F64_URb` — `[.FTZ] [.F64].F16ONLY:dstfmt.srcfmt [.Round1] Rd , [-] [||] URb [.HSEL]`
- `f2f_f64_upconvert__R_UR32_R_RUR` — SIDL `F2F64_URb` — `[.FTZ] [.F64].F32ONLY:dstfmt.srcfmt [.Round1] Rd , [-] [||] URb`

### F2FP (23 classes)

- `f2fp__RCR` — SIDL `F2FP_Cb` — `[.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.PACK_ABONLY] [.RNDMODE_RN_RZ] Rd , Ra , c[bank][addr]`
- `f2fp__RCxR` — SIDL `F2FP_CXb` — `[.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.PACK_ABONLY] [.RNDMODE_RN_RZ] Rd , Ra , c[bank][addr]`
- `f2fp__RIR` — SIDL `F2FP_Ib` — `[.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.PACK_ABONLY] [.RNDMODE_RN_RZ] Rd , Ra , Sb`
- `f2fp__RRR` — SIDL `F2FP_Rb` — `[.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.PACK_ABONLY] [.RNDMODE_RN_RZ] Rd , Ra , Rb`
- `f2fp__RUR` — SIDL `F2FP_URb` — `[.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.PACK_ABONLY] [.RNDMODE_RN_RZ] Rd , Ra , URb`
- `f2fp_merge_c__RCR` — SIDL `F2FP_Cb` — `[.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.MERGE_CONLY] [.RNDMODE_RN_RZ] Rd , c[bank][addr] , Rc [.EXTRACT]`
- `f2fp_merge_c__RCxR` — SIDL `F2FP_CXb` — `[.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.MERGE_CONLY] [.RNDMODE_RN_RZ] Rd , c[bank][addr] , Rc [.EXTRACT]`
- `f2fp_merge_c__RIR` — SIDL `F2FP_Ib` — `[.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.MERGE_CONLY] [.RNDMODE_RN_RZ] Rd , Sb , Rc [.EXTRACT]`
- `f2fp_merge_c__RRC` — SIDL `F2FP_Cc` — `[.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.MERGE_CONLY] [.RNDMODE_RN_RZ] Rd , Rb , c[bank][addr] [.EXTRACT]`
- `f2fp_merge_c__RRCx` — SIDL `F2FP_CXc` — `[.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.MERGE_CONLY] [.RNDMODE_RN_RZ] Rd , Rb , c[bank][addr] [.EXTRACT]`
- `f2fp_merge_c__RRI` — SIDL `F2FP_Ic` — `[.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.MERGE_CONLY] [.RNDMODE_RN_RZ] Rd , Rb , Sc [.EXTRACT]`
- `f2fp_merge_c__RRR` — SIDL `F2FP_Rb` — `[.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.MERGE_CONLY] [.RNDMODE_RN_RZ] Rd , Rb , Rc [.EXTRACT]`
- `f2fp_merge_c__RRU` — SIDL `F2FP_URc` — `[.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.MERGE_CONLY] [.RNDMODE_RN_RZ] Rd , Rb , URc [.EXTRACT]`
- `f2fp_merge_c__RUR` — SIDL `F2FP_URb` — `[.SATFINITE] [.RELU] [.DSTFMT] [.F32ONLY_hmma] [.MERGE_CONLY] [.RNDMODE_RN_RZ] Rd , URb , Rc [.EXTRACT]`
- `f2fp_rs__RCR` — SIDL `F2FP_Cb` — `[.SATFINITE] [.RELU] [.F16ONLY_hmma] [.F32ONLY_hmma] [.MERGE] [.RSONLY] [.RNDSRC] [.RNDSZ] [.RNDTH] Rd , Ra , c[bank][addr] , Rc [.EXTRACT]`
- `f2fp_rs__RCxR` — SIDL `F2FP_CXb` — `[.SATFINITE] [.RELU] [.F16ONLY_hmma] [.F32ONLY_hmma] [.MERGE] [.RSONLY] [.RNDSRC] [.RNDSZ] [.RNDTH] Rd , Ra , c[bank][addr] , Rc [.EXTRACT]`
- `f2fp_rs__RIR` — SIDL `F2FP_Ib` — `[.SATFINITE] [.RELU] [.F16ONLY_hmma] [.F32ONLY_hmma] [.MERGE] [.RSONLY] [.RNDSRC] [.RNDSZ] [.RNDTH] Rd , Ra , Sb , Rc [.EXTRACT]`
- `f2fp_rs__RRC` — SIDL `F2FP_Cc` — `[.SATFINITE] [.RELU] [.F16ONLY_hmma] [.F32ONLY_hmma] [.MERGE] [.RSONLY] [.RNDSRC] [.RNDSZ] [.RNDTH] Rd , Ra , Rb , c[bank][addr] [.EXTRACT]`
- `f2fp_rs__RRCx` — SIDL `F2FP_CXc` — `[.SATFINITE] [.RELU] [.F16ONLY_hmma] [.F32ONLY_hmma] [.MERGE] [.RSONLY] [.RNDSRC] [.RNDSZ] [.RNDTH] Rd , Ra , Rb , c[bank][addr] [.EXTRACT]`
- `f2fp_rs__RRI` — SIDL `F2FP_Ic` — `[.SATFINITE] [.RELU] [.F16ONLY_hmma] [.F32ONLY_hmma] [.MERGE] [.RSONLY] [.RNDSRC] [.RNDSZ] [.RNDTH] Rd , Ra , Rb , Sc [.EXTRACT]`
- `f2fp_rs__RRR` — SIDL `F2FP_Rb` — `[.SATFINITE] [.RELU] [.F16ONLY_hmma] [.F32ONLY_hmma] [.MERGE] [.RSONLY] [.RNDSRC] [.RNDSZ] [.RNDTH] Rd , Ra , Rb , Rc [.EXTRACT]`
- `f2fp_rs__RRU` — SIDL `F2FP_URc` — `[.SATFINITE] [.RELU] [.F16ONLY_hmma] [.F32ONLY_hmma] [.MERGE] [.RSONLY] [.RNDSRC] [.RNDSZ] [.RNDTH] Rd , Ra , Rb , URc [.EXTRACT]`
- `f2fp_rs__RUR` — SIDL `F2FP_URb` — `[.SATFINITE] [.RELU] [.F16ONLY_hmma] [.F32ONLY_hmma] [.MERGE] [.RSONLY] [.RNDSRC] [.RNDSZ] [.RNDTH] Rd , Ra , URb , Rc [.EXTRACT]`

### F2I (30 classes)

- `f2i_Rd64__CXb_16b` — SIDL `F2I64_CXb` — `[.FTZ] [.DSTFMT_U64_S64] [.Float16] [.Round3] [.NTZ] Rd , [-] [||] c[bank][addr] [.HSEL]`
- `f2i_Rd64__CXb_32b` — SIDL `F2I64_CXb` — `[.FTZ] [.DSTFMT_U64_S64] [.Float32] [.Round3] [.NTZ] Rd , [-] [||] c[bank][addr]`
- `f2i_Rd64__CXb_64b` — SIDL `F2I64_CXb` — `[.FTZ] [.DSTFMT_U64_S64] [.Float64] [.Round3] [.NTZ] Rd , [-] [||] c[bank][addr]`
- `f2i_Rd64__Cb_16b` — SIDL `F2I64_C` — `[.FTZ] [.DSTFMT_U64_S64] [.Float16] [.Round3] [.NTZ] Rd , [-] [||] c[bank][addr] [.HSEL]`
- `f2i_Rd64__Cb_32b` — SIDL `F2I64_C` — `[.FTZ] [.DSTFMT_U64_S64] [.Float32] [.Round3] [.NTZ] Rd , [-] [||] c[bank][addr]`
- `f2i_Rd64__Cb_64b` — SIDL `F2I64_C` — `[.FTZ] [.DSTFMT_U64_S64] [.Float64] [.Round3] [.NTZ] Rd , [-] [||] c[bank][addr]`
- `f2i_Rd64__IU_32b` — SIDL `F2I64_I` — `[.FTZ] [.DSTFMT_U64_S64] [.Float32] [.Round3] [.NTZ] Rd , Sb`
- `f2i_Rd64__Ib_16b` — SIDL `F2I64_I` — `[.FTZ] [.DSTFMT_U64_S64] [.Float16] [.Round3] [.NTZ] Rd , Sb`
- `f2i_Rd64__Ib_64b` — SIDL `F2I64_I` — `[.FTZ] [.DSTFMT_U64_S64] [.Float64] [.Round3] [.NTZ] Rd , Sb`
- `f2i_Rd64__Rb_16b` — SIDL `F2I64_R` — `[.FTZ] [.DSTFMT_U64_S64] [.Float16] [.Round3] [.NTZ] Rd , [-] [||] Rb [.HSEL]`
- `f2i_Rd64__Rb_32b` — SIDL `F2I64_R` — `[.FTZ] [.DSTFMT_U64_S64] [.Float32] [.Round3] [.NTZ] Rd , [-] [||] Rb`
- `f2i_Rd64__Rb_64b` — SIDL `F2I64_R` — `[.FTZ] [.DSTFMT_U64_S64] [.Float64] [.Round3] [.NTZ] Rd , [-] [||] Rb`
- `f2i_Rd64__URb_16b` — SIDL `F2I64_URb` — `[.FTZ] [.DSTFMT_U64_S64] [.Float16] [.Round3] [.NTZ] Rd , [-] [||] URb [.HSEL]`
- `f2i_Rd64__URb_32b` — SIDL `F2I64_URb` — `[.FTZ] [.DSTFMT_U64_S64] [.Float32] [.Round3] [.NTZ] Rd , [-] [||] URb`
- `f2i_Rd64__URb_64b` — SIDL `F2I64_URb` — `[.FTZ] [.DSTFMT_U64_S64] [.Float64] [.Round3] [.NTZ] Rd , [-] [||] URb`
- `f2i__CXb_16b` — SIDL `F2I_CXb` — `[.FTZ] [.DSTFMT_U8_S8_U16_S16_U32_S32] [.Float16] [.Round3] [.NTZ] Rd , [-] [||] c[bank][addr] [.HSEL]`
- `f2i__CXb_32b` — SIDL `F2I_CXb` — `[.FTZ] [.DSTFMT_U8_S8_U16_S16_U32_S32] [.Float32] [.Round3] [.NTZ] Rd , [-] [||] c[bank][addr]`
- `f2i__CXb_64b` — SIDL `F2I64_CXb` — `[.FTZ] [.DSTFMT_U8_S8_U16_S16_U32_S32] [.Float64] [.Round3] [.NTZ] Rd , [-] [||] c[bank][addr]`
- `f2i__Cb_16b` — SIDL `F2I_C` — `[.FTZ] [.DSTFMT_U8_S8_U16_S16_U32_S32] [.Float16] [.Round3] [.NTZ] Rd , [-] [||] c[bank][addr] [.HSEL]`
- `f2i__Cb_32b` — SIDL `F2I_C` — `[.FTZ] [.DSTFMT_U8_S8_U16_S16_U32_S32] [.Float32] [.Round3] [.NTZ] Rd , [-] [||] c[bank][addr]`
- `f2i__Cb_64b` — SIDL `F2I64_C` — `[.FTZ] [.DSTFMT_U8_S8_U16_S16_U32_S32] [.Float64] [.Round3] [.NTZ] Rd , [-] [||] c[bank][addr]`
- `f2i__IU_32b` — SIDL `F2I_I` — `[.FTZ] [.DSTFMT_U8_S8_U16_S16_U32_S32] [.Float32] [.Round3] [.NTZ] Rd , Sb`
- `f2i__Ib_16b` — SIDL `F2I_I` — `[.FTZ] [.DSTFMT_U8_S8_U16_S16_U32_S32] [.Float16] [.Round3] [.NTZ] Rd , Sb`
- `f2i__Ib_64b` — SIDL `F2I64_I` — `[.FTZ] [.DSTFMT_U8_S8_U16_S16_U32_S32] [.Float64] [.Round3] [.NTZ] Rd , Sb`
- `f2i__Rb_16b` — SIDL `F2I_R` — `[.FTZ] [.DSTFMT_U8_S8_U16_S16_U32_S32] [.Float16] [.Round3] [.NTZ] Rd , [-] [||] Rb [.HSEL]`
- `f2i__Rb_32b` — SIDL `F2I_R` — `[.FTZ] [.DSTFMT_U8_S8_U16_S16_U32_S32] [.Float32] [.Round3] [.NTZ] Rd , [-] [||] Rb`
- `f2i__Rb_64b` — SIDL `F2I64_R` — `[.FTZ] [.DSTFMT_U8_S8_U16_S16_U32_S32] [.Float64] [.Round3] [.NTZ] Rd , [-] [||] Rb`
- `f2i__URb_16b` — SIDL `F2I_URb` — `[.FTZ] [.DSTFMT_U8_S8_U16_S16_U32_S32] [.Float16] [.Round3] [.NTZ] Rd , [-] [||] URb [.HSEL]`
- `f2i__URb_32b` — SIDL `F2I_URb` — `[.FTZ] [.DSTFMT_U8_S8_U16_S16_U32_S32] [.Float32] [.Round3] [.NTZ] Rd , [-] [||] URb`
- `f2i__URb_64b` — SIDL `F2I64_URb` — `[.FTZ] [.DSTFMT_U8_S8_U16_S16_U32_S32] [.Float64] [.Round3] [.NTZ] Rd , [-] [||] URb`

### I2F (40 classes)

- `i2f_Rd64__CX_16b` — SIDL `I2F64_CXb` — `[.Float64] [.SRCFMT_U16_S16] [.Round1] Rd , c[bank][addr] [.HSEL]`
- `i2f_Rd64__CX_32b` — SIDL `I2F64_CXb` — `[.Float64] [.SRCFMT_U32_S32] [.Round1] Rd , c[bank][addr]`
- `i2f_Rd64__CX_64b` — SIDL `I2F64_CXb` — `[.Float64] [.DSTFMT_U64_S64] [.Round1] Rd , c[bank][addr]`
- `i2f_Rd64__CX_8b` — SIDL `I2F64_CXb` — `[.Float64] [.SRCFMT_U8_S8] [.Round1] Rd , c[bank][addr] [.B3B0]`
- `i2f_Rd64__Cb_16b` — SIDL `I2F64_C` — `[.Float64] [.SRCFMT_U16_S16] [.Round1] Rd , c[bank][addr] [.HSEL]`
- `i2f_Rd64__Cb_32b` — SIDL `I2F64_C` — `[.Float64] [.SRCFMT_U32_S32] [.Round1] Rd , c[bank][addr]`
- `i2f_Rd64__Cb_64b` — SIDL `I2F64_C` — `[.Float64] [.DSTFMT_U64_S64] [.Round1] Rd , c[bank][addr]`
- `i2f_Rd64__Cb_8b` — SIDL `I2F64_C` — `[.Float64] [.SRCFMT_U8_S8] [.Round1] Rd , c[bank][addr] [.B3B0]`
- `i2f_Rd64__IS_32b` — SIDL `I2F64_I` — `[.Float64] [.S32ONLY] [.Round1] Rd , Sb`
- `i2f_Rd64__IS_64b` — SIDL `I2F64_I` — `[.Float64] [.S64ONLY] [.Round1] Rd , Sb`
- `i2f_Rd64__IU_32b` — SIDL `I2F64_I` — `[.Float64] [.U32ONLY_i2f] [.Round1] Rd , Sb`
- `i2f_Rd64__IU_64b` — SIDL `I2F64_I` — `[.Float64] [.U64ONLY] [.Round1] Rd , Sb`
- `i2f_Rd64__Rb_16b` — SIDL `I2F64_R` — `[.Float64] [.SRCFMT_U16_S16] [.Round1] Rd , Rb [.HSEL]`
- `i2f_Rd64__Rb_32b` — SIDL `I2F64_R` — `[.Float64] [.SRCFMT_U32_S32] [.Round1] Rd , Rb`
- `i2f_Rd64__Rb_64b` — SIDL `I2F64_R` — `[.Float64] [.DSTFMT_U64_S64] [.Round1] Rd , Rb`
- `i2f_Rd64__Rb_8b` — SIDL `I2F64_R` — `[.Float64] [.SRCFMT_U8_S8] [.Round1] Rd , Rb [.B3B0]`
- `i2f_Rd64__UR_16b` — SIDL `I2F64_URb` — `[.Float64] [.SRCFMT_U16_S16] [.Round1] Rd , URb [.HSEL]`
- `i2f_Rd64__UR_32b` — SIDL `I2F64_URb` — `[.Float64] [.SRCFMT_U32_S32] [.Round1] Rd , URb`
- `i2f_Rd64__UR_64b` — SIDL `I2F64_URb` — `[.Float64] [.DSTFMT_U64_S64] [.Round1] Rd , URb`
- `i2f_Rd64__UR_8b` — SIDL `I2F64_URb` — `[.Float64] [.SRCFMT_U8_S8] [.Round1] Rd , URb [.B3B0]`
- `i2f__CX_16b` — SIDL `I2F_CXb` — `[.DSTFMT_F16_F32] [.SRCFMT_U16_S16] [.Round1] Rd , c[bank][addr] [.HSEL]`
- `i2f__CX_32b` — SIDL `I2F_CXb` — `[.DSTFMT_F16_F32] [.SRCFMT_U32_S32] [.Round1] Rd , c[bank][addr]`
- `i2f__CX_64b` — SIDL `I2F64_CXb` — `[.DSTFMT_F16_F32] [.DSTFMT_U64_S64] [.Round1] Rd , c[bank][addr]`
- `i2f__CX_8b` — SIDL `I2F_CXb` — `[.DSTFMT_F16_F32] [.SRCFMT_U8_S8] [.Round1] Rd , c[bank][addr] [.B3B0]`
- `i2f__Cb_16b` — SIDL `I2F_C` — `[.DSTFMT_F16_F32] [.SRCFMT_U16_S16] [.Round1] Rd , c[bank][addr] [.HSEL]`
- `i2f__Cb_32b` — SIDL `I2F_C` — `[.DSTFMT_F16_F32] [.SRCFMT_U32_S32] [.Round1] Rd , c[bank][addr]`
- `i2f__Cb_64b` — SIDL `I2F64_C` — `[.DSTFMT_F16_F32] [.DSTFMT_U64_S64] [.Round1] Rd , c[bank][addr]`
- `i2f__Cb_8b` — SIDL `I2F_C` — `[.DSTFMT_F16_F32] [.SRCFMT_U8_S8] [.Round1] Rd , c[bank][addr] [.B3B0]`
- `i2f__IS_32b` — SIDL `I2F_I` — `[.DSTFMT_F16_F32] [.S32ONLY] [.Round1] Rd , Sb`
- `i2f__IS_64b` — SIDL `I2F64_I` — `[.DSTFMT_F16_F32] [.S64ONLY] [.Round1] Rd , Sb`
- `i2f__IU_32b` — SIDL `I2F_I` — `[.DSTFMT_F16_F32] [.U32ONLY_i2f] [.Round1] Rd , Sb`
- `i2f__IU_64b` — SIDL `I2F64_I` — `[.DSTFMT_F16_F32] [.U64ONLY] [.Round1] Rd , Sb`
- `i2f__Rb_16b` — SIDL `I2F_R` — `[.DSTFMT_F16_F32] [.SRCFMT_U16_S16] [.Round1] Rd , Rb [.HSEL]`
- `i2f__Rb_32b` — SIDL `I2F_R` — `[.DSTFMT_F16_F32] [.SRCFMT_U32_S32] [.Round1] Rd , Rb`
- `i2f__Rb_64b` — SIDL `I2F64_R` — `[.DSTFMT_F16_F32] [.DSTFMT_U64_S64] [.Round1] Rd , Rb`
- `i2f__Rb_8b` — SIDL `I2F_R` — `[.DSTFMT_F16_F32] [.SRCFMT_U8_S8] [.Round1] Rd , Rb [.B3B0]`
- `i2f__UR_16b` — SIDL `I2F_URb` — `[.DSTFMT_F16_F32] [.SRCFMT_U16_S16] [.Round1] Rd , URb [.HSEL]`
- `i2f__UR_32b` — SIDL `I2F_URb` — `[.DSTFMT_F16_F32] [.SRCFMT_U32_S32] [.Round1] Rd , URb`
- `i2f__UR_64b` — SIDL `I2F64_URb` — `[.DSTFMT_F16_F32] [.DSTFMT_U64_S64] [.Round1] Rd , URb`
- `i2f__UR_8b` — SIDL `I2F_URb` — `[.DSTFMT_F16_F32] [.SRCFMT_U8_S8] [.Round1] Rd , URb [.B3B0]`

### I2I (5 classes)

- `i2i__RCR_RCR` — SIDL `I2I_Cb` — `[.DSTFMT_i2i] [.S32ONLY_i2i] [.SATONLY] Rd , c[bank][addr]`
- `i2i__RCxR_RCxR` — SIDL `I2I_CXb` — `[.DSTFMT_i2i] [.S32ONLY_i2i] [.SATONLY] Rd , c[bank][addr]`
- `i2i__RRR_RRR` — SIDL `I2I_Rb` — `[.DSTFMT_i2i] [.S32ONLY_i2i] [.SATONLY] Rd , Rb`
- `i2i__RUR_RUR` — SIDL `I2I_URb` — `[.DSTFMT_i2i] [.S32ONLY_i2i] [.SATONLY] Rd , URb`
- `i2i__RsIR_RIR` — SIDL `I2I_Ib` — `[.DSTFMT_i2i] [.S32ONLY_i2i] [.SATONLY] Rd , Sb`

### I2IP (15 classes)

- `i2ip_24__RCR_RCR` — SIDL `I2IP_Cb` — `[.DSTFMT_S4_U4] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , c[bank][addr] , Rc [.ONLY24]`
- `i2ip_24__RCxR_RCxR` — SIDL `I2IP_CXb` — `[.DSTFMT_S4_U4] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , c[bank][addr] , Rc [.ONLY24]`
- `i2ip_24__RRR_RRR` — SIDL `I2IP_Rb` — `[.DSTFMT_S4_U4] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , Rb , Rc [.ONLY24]`
- `i2ip_24__RUR_RUR` — SIDL `I2IP_URb` — `[.DSTFMT_S4_U4] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , URb , Rc [.ONLY24]`
- `i2ip_24__RsIR_RIR` — SIDL `I2IP_Ib` — `[.DSTFMT_S4_U4] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , Sb , Rc [.ONLY24]`
- `i2ip_28__RCR_RCR` — SIDL `I2IP_Cb` — `[.DSTFMT_S2_U2] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , c[bank][addr] , Rc [.ONLY28]`
- `i2ip_28__RCxR_RCxR` — SIDL `I2IP_CXb` — `[.DSTFMT_S2_U2] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , c[bank][addr] , Rc [.ONLY28]`
- `i2ip_28__RRR_RRR` — SIDL `I2IP_Rb` — `[.DSTFMT_S2_U2] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , Rb , Rc [.ONLY28]`
- `i2ip_28__RUR_RUR` — SIDL `I2IP_URb` — `[.DSTFMT_S2_U2] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , URb , Rc [.ONLY28]`
- `i2ip_28__RsIR_RIR` — SIDL `I2IP_Ib` — `[.DSTFMT_S2_U2] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , Sb , Rc [.ONLY28]`
- `i2ip__RCR_RCR` — SIDL `I2IP_Cb` — `[.DSTFMT_i2i] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , c[bank][addr] , Rc [.HSEL]`
- `i2ip__RCxR_RCxR` — SIDL `I2IP_CXb` — `[.DSTFMT_i2i] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , c[bank][addr] , Rc [.HSEL]`
- `i2ip__RRR_RRR` — SIDL `I2IP_Rb` — `[.DSTFMT_i2i] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , Rb , Rc [.HSEL]`
- `i2ip__RUR_RUR` — SIDL `I2IP_URb` — `[.DSTFMT_i2i] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , URb , Rc [.HSEL]`
- `i2ip__RsIR_RIR` — SIDL `I2IP_Ib` — `[.DSTFMT_i2i] [.S32ONLY_i2i] [.SATONLY] Rd , Ra , Sb , Rc [.HSEL]`

### FRND (15 classes)

- `frnd__f16_C` — SIDL `FRND_C` — `[.FTZ] [.F16ONLY] [.Round3] Rd , [-] [||] c[bank][addr] [.HSEL]`
- `frnd__f16_CXb` — SIDL `FRND_CXb` — `[.FTZ] [.F16ONLY] [.Round3] Rd , [-] [||] c[bank][addr] [.HSEL]`
- `frnd__f16_I` — SIDL `FRND_I` — `[.FTZ] [.F16ONLY] [.Round3] Rd , Sb`
- `frnd__f16_R` — SIDL `FRND_R` — `[.FTZ] [.F16ONLY] [.Round3] Rd , [-] [||] Rb [.HSEL]`
- `frnd__f16_URb` — SIDL `FRND_URb` — `[.FTZ] [.F16ONLY] [.Round3] Rd , [-] [||] URb [.HSEL]`
- `frnd__f32_C` — SIDL `FRND_C` — `[.FTZ] [.F32ONLY] [.Round3] Rd , [-] [||] c[bank][addr]`
- `frnd__f32_CXb` — SIDL `FRND_CXb` — `[.FTZ] [.F32ONLY] [.Round3] Rd , [-] [||] c[bank][addr]`
- `frnd__f32_I` — SIDL `FRND_I` — `[.FTZ] [.F32ONLY] [.Round3] Rd , Sb`
- `frnd__f32_R` — SIDL `FRND_R` — `[.FTZ] [.F32ONLY] [.Round3] Rd , [-] [||] Rb`
- `frnd__f32_URb` — SIDL `FRND_URb` — `[.FTZ] [.F32ONLY] [.Round3] Rd , [-] [||] URb`
- `frnd__f64_C` — SIDL `FRND64_C` — `[.FTZ] [.F64ONLY] [.Round3] Rd , [-] [||] c[bank][addr]`
- `frnd__f64_CXb` — SIDL `FRND64_CXb` — `[.FTZ] [.F64ONLY] [.Round3] Rd , [-] [||] c[bank][addr]`
- `frnd__f64_I` — SIDL `FRND64_I` — `[.FTZ] [.F64ONLY] [.Round3] Rd , Sb`
- `frnd__f64_R` — SIDL `FRND64_R` — `[.FTZ] [.F64ONLY] [.Round3] Rd , [-] [||] Rb`
- `frnd__f64_URb` — SIDL `FRND64_URb` — `[.FTZ] [.F64ONLY] [.Round3] Rd , [-] [||] URb`

### MOV (5 classes)

- `mov__RC` — SIDL `MOV_c` — `Rd , c[bank][addr] , PixMaskU04`
- `mov__RCx` — SIDL `MOV_CXb` — `Rd , c[bank][addr] , PixMaskU04`
- `mov__RI` — SIDL `MOV_Imm` — `Rd , Sb , PixMaskU04`
- `mov__RR` — SIDL `MOV_Rb` — `Rd , Rb , PixMaskU04`
- `mov__RU` — SIDL `MOV_URb` — `Rd , URb , PixMaskU04`

### MOVM (1 classes)

- `movm_` — SIDL `-` — `[.LDSM_SZ] [.MOVM_MODE] Rd , Ra`

### PRMT (9 classes)

- `prmt__RCR_RCR` — SIDL `PRMT_C_Rc` — `[.PMode] Rd , Ra , c[bank][addr] , Rc`
- `prmt__RCxR_RCxR` — SIDL `PRMT_CXb_Rc` — `[.PMode] Rd , Ra , c[bank][addr] , Rc`
- `prmt__RRC_RRC` — SIDL `PRMT_Rb_C` — `[.PMode] Rd , Ra , Rb , c[bank][addr]`
- `prmt__RRCx_RRCx` — SIDL `PRMT_Rb_CXc` — `[.PMode] Rd , Ra , Rb , c[bank][addr]`
- `prmt__RRR_RRR` — SIDL `PRMT_Rb_Rc` — `[.PMode] Rd , Ra , Rb , Rc`
- `prmt__RRU_RRU` — SIDL `PRMT_Rb_URc` — `[.PMode] Rd , Ra , Rb , URc`
- `prmt__RRuI_RRI` — SIDL `PRMT_Rb_Imm` — `[.PMode] Rd , Ra , Rb , Sc`
- `prmt__RUR_RUR` — SIDL `PRMT_URb_Rc` — `[.PMode] Rd , Ra , URb , Rc`
- `prmt__RuIR_RIR` — SIDL `PRMT_Imm_Rc` — `[.PMode] Rd , Ra , Sb , Rc`

### SEL (5 classes)

- `sel__RCR_RCR` — SIDL `SEL_C` — `Rd , Ra , c[bank][addr] , [!]Pp`
- `sel__RCxR_RCxR` — SIDL `SEL_CXb` — `Rd , Ra , c[bank][addr] , [!]Pp`
- `sel__RRR_RRR` — SIDL `SEL_Rb` — `Rd , Ra , Rb , [!]Pp`
- `sel__RUR_RUR` — SIDL `SEL_URb` — `Rd , Ra , URb , [!]Pp`
- `sel__RuIR_RIR` — SIDL `SEL_Imm` — `Rd , Ra , Sb , [!]Pp`

### SGXT (5 classes)

- `sgxt__RCR_RCR` — SIDL `SGXT_C` — `[.CWMode] [.FMT] Rd , Ra , c[bank][addr]`
- `sgxt__RCxR_RCxR` — SIDL `SGXT_CXb` — `[.CWMode] [.FMT] Rd , Ra , c[bank][addr]`
- `sgxt__RRR_RRR` — SIDL `SGXT_Rb` — `[.CWMode] [.FMT] Rd , Ra , Rb`
- `sgxt__RUR_RUR` — SIDL `SGXT_URb` — `[.CWMode] [.FMT] Rd , Ra , URb`
- `sgxt__RuIR_RIR` — SIDL `SGXT_Imm` — `[.CWMode] [.FMT] Rd , Ra , Sb`

### SHFL (4 classes)

- `shfl__RII` — SIDL `SHFL_Imm_Imm` — `[.Shflmd] Pu , Rd , Ra , Sb , Sc`
- `shfl__RIR` — SIDL `SHFL_Imm_Rc` — `[.Shflmd] Pu , Rd , Ra , Sb , Rc`
- `shfl__RRI` — SIDL `SHFL_Rb_Imm` — `[.Shflmd] Pu , Rd , Ra , Rb , Sc`
- `shfl__RRR` — SIDL `SHFL_Rb_Rc` — `[.Shflmd] Pu , Rd , Ra , Rb , Rc`

### PLOP3 (14 classes)

- `plop3_lut_2out_` — SIDL `PLOP3_0` — `[.LUTOnly] Pu , Pv , [!]Pp , [!]Pq , [!]Pr , uimm8 , vimm8`
- `plop3_lut_2out_1reg__RCR` — SIDL `PLOP3_1_C` — `[.LUTOnly] Pu , Pv , [!]Pp , c[bank][addr] [.SIGNONLY] , [!]Pr , uimm8 , vimm8`
- `plop3_lut_2out_1reg__RCxR` — SIDL `PLOP3_1_CXb` — `[.LUTOnly] Pu , Pv , [!]Pp , c[bank][addr] [.SIGNONLY] , [!]Pr , uimm8 , vimm8`
- `plop3_lut_2out_1reg__RRR` — SIDL `PLOP3_1_R` — `[.LUTOnly] Pu , Pv , [!]Pp , Rb [.SIGNONLY] , [!]Pr , uimm8 , vimm8`
- `plop3_lut_2out_1reg__RUR` — SIDL `PLOP3_1_URb` — `[.LUTOnly] Pu , Pv , [!]Pp , URb [.SIGNONLY] , [!]Pr , uimm8 , vimm8`
- `plop3_lut_2out_2reg__RCR` — SIDL `PLOP3_2_C` — `[.LUTOnly] Pu , Pv , [!]Pp , c[bank][addr] [.SIGNONLY] , Rc [.SIGNONLY] , uimm8 , vimm8`
- `plop3_lut_2out_2reg__RCxR` — SIDL `PLOP3_2_CXb` — `[.LUTOnly] Pu , Pv , [!]Pp , c[bank][addr] [.SIGNONLY] , Rc [.SIGNONLY] , uimm8 , vimm8`
- `plop3_lut_2out_2reg__RRR` — SIDL `PLOP3_2_R` — `[.LUTOnly] Pu , Pv , [!]Pp , Rb [.SIGNONLY] , Rc [.SIGNONLY] , uimm8 , vimm8`
- `plop3_lut_2out_2reg__RUR` — SIDL `PLOP3_2_URb` — `[.LUTOnly] Pu , Pv , [!]Pp , URb [.SIGNONLY] , Rc [.SIGNONLY] , uimm8 , vimm8`
- `plop3_lut_2out_3reg__RCR` — SIDL `PLOP3_3_C` — `[.LUTOnly] Pu , Pv , Ra [.SIGNONLY] , c[bank][addr] [.SIGNONLY] , Rc [.SIGNONLY] , uimm8 , vimm8`
- `plop3_lut_2out_3reg__RCxR` — SIDL `PLOP3_3_CXb` — `[.LUTOnly] Pu , Pv , Ra [.SIGNONLY] , c[bank][addr] [.SIGNONLY] , Rc [.SIGNONLY] , uimm8 , vimm8`
- `plop3_lut_2out_3reg__RRR` — SIDL `PLOP3_3_R` — `[.LUTOnly] Pu , Pv , Ra [.SIGNONLY] , Rb [.SIGNONLY] , Rc [.SIGNONLY] , uimm8 , vimm8`
- `plop3_lut_2out_3reg__RUR` — SIDL `PLOP3_3_URb` — `[.LUTOnly] Pu , Pv , Ra [.SIGNONLY] , URb [.SIGNONLY] , Rc [.SIGNONLY] , uimm8 , vimm8`
- `plop3_lut_2out_uniform_` — SIDL `PLOP3_0` — `[.LUTOnly] Pu , Pv , [!]Pp , [!]Pq , [!]UniformUPr , uimm8 , vimm8`

### P2R (5 classes)

- `p2r__RCR_RCR` — SIDL `P2R_C` — `[.B3B0] Rd , PR:Pr , Ra , c[bank][addr]`
- `p2r__RCxR_RCxR` — SIDL `P2R_CXb` — `[.B3B0] Rd , PR:Pr , Ra , c[bank][addr]`
- `p2r__RRR_RRR` — SIDL `P2R_Rb` — `[.B3B0] Rd , PR:Pr , Ra , Rb`
- `p2r__RUR_RUR` — SIDL `P2R_URb` — `[.B3B0] Rd , PR:Pr , Ra , URb`
- `p2r__RsIR_RIR` — SIDL `P2R_Imm` — `[.B3B0] Rd , PR:Pr , Ra , Sb`

### R2P (5 classes)

- `r2p__RCR` — SIDL `R2P_C` — `PR:PR , Ra [.B3B0] , c[bank][addr]`
- `r2p__RCxR` — SIDL `R2P_CXb` — `PR:PR , Ra [.B3B0] , c[bank][addr]`
- `r2p__RIR` — SIDL `R2P_Imm` — `PR:PR , Ra [.B3B0] , Sb`
- `r2p__RRR` — SIDL `R2P_Rb` — `PR:PR , Ra [.B3B0] , Rb`
- `r2p__RUR` — SIDL `R2P_URb` — `PR:PR , Ra [.B3B0] , URb`

### LD (10 classes)

- `ld__sImmOffset` — SIDL `LD` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Rd , [ Ra + Ra_offset ] , [!]Pnz`
- `ld__uImmOffset` — SIDL `LD` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Rd , [ RZ + Ra_offset ] , [!]Pnz`
- `ld_uniform__Ra32` — SIDL `LD_URb` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Rd , [ Ra [.U32ONLY] + UniformRa_URb + Ra_offset ] , [!]Pnz`
- `ld_uniform__Ra64` — SIDL `LD_URb` — `[.EONLY] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Rd , [ Ra [.ONLY64] + UniformRa_URb + Ra_offset ] , [!]Pnz`
- `ld_uniform__RaRZ` — SIDL `LD_URb` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Rd , [ RZ + UniformRa_URb + Ra_offset ] , [!]Pnz`
- `ld_zd__sImmOffset` — SIDL `LD` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] [.ZDONLY] Pu , Rd , [ Ra + Ra_offset ] , [!]Pnz`
- `ld_zd__uImmOffset` — SIDL `LD` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] [.ZDONLY] Pu , Rd , [ RZ + Ra_offset ] , [!]Pnz`
- `ld_zd_uniform__Ra32` — SIDL `LD_URb` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] [.ZDONLY] Pu , Rd , [ Ra [.U32ONLY] + UniformRa_URb + Ra_offset ] , [!]Pnz`
- `ld_zd_uniform__Ra64` — SIDL `LD_URb` — `[.EONLY] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] [.ZDONLY] Pu , Rd , [ Ra [.ONLY64] + UniformRa_URb + Ra_offset ] , [!]Pnz`
- `ld_zd_uniform__RaRZ` — SIDL `LD_URb` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] [.ZDONLY] Pu , Rd , [ RZ + UniformRa_URb + Ra_offset ] , [!]Pnz`

### LDC (4 classes)

- `ldc__RaNonRZ` — SIDL `LDC` — `[.SZ_U8_S8_U16_S16_32_64] [.AdMode] Rd , c[bank][addr]`
- `ldc__RaRZ` — SIDL `LDC` — `[.SZ_U8_S8_U16_S16_32_64] [.AdMode] Rd , c[bank][addr]`
- `ldc_ur__URRzI` — SIDL `LDC_URa_Rb` — `[.SZ_U8_S8_U16_S16_32_64] Rd , c[bank][addr]`
- `ldc_ur__URnonRzI` — SIDL `LDC_URa_Rb` — `[.SZ_U8_S8_U16_S16_32_64] Rd , c[bank][addr]`

### LDG (10 classes)

- `ldg__sImmOffset` — SIDL `LDG` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Pu , Rd , [ Ra + Ra_offset ] , [!]Pnz`
- `ldg__uImmOffset` — SIDL `LDG` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Pu , Rd , [ RZ + Ra_offset ] , [!]Pnz`
- `ldg_uniform__Ra32` — SIDL `LDG_URb` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Pu , Rd , [ Ra [.U32ONLY] + UniformRa_URb + Ra_offset ] , [!]Pnz`
- `ldg_uniform__Ra64` — SIDL `LDG_URb` — `[.EONLY] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Pu , Rd , [ Ra [.ONLY64] + UniformRa_URb + Ra_offset ] , [!]Pnz`
- `ldg_uniform__RaRZ` — SIDL `LDG_URb` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] Pu , Rd , [ RZ + UniformRa_URb + Ra_offset ] , [!]Pnz`
- `ldg_zd__sImmOffset` — SIDL `LDG` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] [.ZDONLY] Pu , Rd , [ Ra + Ra_offset ] , [!]Pnz`
- `ldg_zd__uImmOffset` — SIDL `LDG` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] [.ZDONLY] Pu , Rd , [ RZ + Ra_offset ] , [!]Pnz`
- `ldg_zd_uniform__Ra32` — SIDL `LDG_URb` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] [.ZDONLY] Pu , Rd , [ Ra [.U32ONLY] + UniformRa_URb + Ra_offset ] , [!]Pnz`
- `ldg_zd_uniform__Ra64` — SIDL `LDG_URb` — `[.EONLY] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] [.ZDONLY] Pu , Rd , [ Ra [.ONLY64] + UniformRa_URb + Ra_offset ] , [!]Pnz`
- `ldg_zd_uniform__RaRZ` — SIDL `LDG_URb` — `[.E] [.COP] [.SP2] [.SIZE3] [.SEM] [.SCO] [.PRIVATE] [.ZDONLY] Pu , Rd , [ RZ + UniformRa_URb + Ra_offset ] , [!]Pnz`

### LDL (3 classes)

- `ldl__sImmOffset` — SIDL `LDL` — `[.COP] [.SZ_U8_S8_U16_S16_32_64_128] Rd , [ Ra + Ra_offset ]`
- `ldl__uImmOffset` — SIDL `LDL` — `[.COP] [.SZ_U8_S8_U16_S16_32_64_128] Rd , [ RZ + Ra_offset ]`
- `ldl_uniform_` — SIDL `LDL_URb` — `[.COP] [.SZ_U8_S8_U16_S16_32_64_128] Rd , [ Ra + UniformRa_URb + Ra_offset ]`

### LDS (6 classes)

- `lds__sImmOffset` — SIDL `LDS` — `[.LDSSIZE_DIST] Rd , [ Ra [.STRIDE] + Ra_offset ]`
- `lds__uImmOffset` — SIDL `LDS` — `[.LDSSIZE_DIST] Rd , [ RZ + Ra_offset ]`
- `lds_uniform_` — SIDL `LDS_URb` — `[.LDSSIZE_DIST] Rd , [ Ra [.STRIDE] + UniformRa_URb + Ra_offset ]`
- `lds_zd__sImmOffset` — SIDL `LDS` — `[.LDSSIZE_DIST] [.ZDONLY] Pu , Rd , [ Ra [.STRIDE] + Ra_offset ]`
- `lds_zd__uImmOffset` — SIDL `LDS` — `[.LDSSIZE_DIST] [.ZDONLY] Pu , Rd , [ RZ + Ra_offset ]`
- `lds_zd_uniform_` — SIDL `LDS_URb` — `[.LDSSIZE_DIST] [.ZDONLY] Pu , Rd , [ Ra [.STRIDE] + UniformRa_URb + Ra_offset ]`

### LDSM (4 classes)

- `ldsm__URsIR` — SIDL `LDSM_URb` — `[.LDSM_SZ] [.LDSM_MODE] [.LDSM_NUM] Rd , [ Ra + UniformRa_URb + Ra_offset ]`
- `ldsm__URuIR` — SIDL `LDSM_URb` — `[.LDSM_SZ] [.LDSM_MODE] [.LDSM_NUM] Rd , [ RZ + UniformRa_URb + Ra_offset ]`
- `ldsm__sImmOffset` — SIDL `LDSM_Rb` — `[.LDSM_SZ] [.LDSM_MODE] [.LDSM_NUM] Rd , [ Ra + Ra_offset ]`
- `ldsm__uImmOffset` — SIDL `LDSM_Rb` — `[.LDSM_SZ] [.LDSM_MODE] [.LDSM_NUM] Rd , [ RZ + Ra_offset ]`

### ST (5 classes)

- `st__sImmOffset` — SIDL `ST` — `[.E] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ Ra + Ra_offset ] , Rb`
- `st__uImmOffset` — SIDL `ST` — `[.E] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ RZ + Ra_offset ] , Rb`
- `st_uniform__Ra32` — SIDL `ST_URc` — `[.E] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ Ra [.U32ONLY] + UniformRa_URc + Ra_offset ] , Rb`
- `st_uniform__Ra64` — SIDL `ST_URc` — `[.EONLY] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ Ra [.ONLY64] + UniformRa_URc + Ra_offset ] , Rb`
- `st_uniform__RaRZ` — SIDL `ST_URc` — `[.E] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ RZ + UniformRa_URc + Ra_offset ] , Rb`

### STG (5 classes)

- `stg__sImmOffset` — SIDL `STG` — `[.E] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ Ra + Ra_offset ] , Rb`
- `stg__uImmOffset` — SIDL `STG` — `[.E] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ RZ + Ra_offset ] , Rb`
- `stg_uniform__Ra32` — SIDL `STG_URc` — `[.E] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ Ra [.U32ONLY] + UniformRa_URc + Ra_offset ] , Rb`
- `stg_uniform__Ra64` — SIDL `STG_URc` — `[.EONLY] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ Ra [.ONLY64] + UniformRa_URc + Ra_offset ] , Rb`
- `stg_uniform__RaRZ` — SIDL `STG_URc` — `[.E] [.COP] [.SIZE3] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [ RZ + UniformRa_URc + Ra_offset ] , Rb`

### STL (3 classes)

- `stl__sImmOffset` — SIDL `STL` — `[.COP] [.SZ_U8_S8_U16_S16_32_64_128] [ Ra + Ra_offset ] , Rb`
- `stl__uImmOffset` — SIDL `STL` — `[.COP] [.SZ_U8_S8_U16_S16_32_64_128] [ RZ + Ra_offset ] , Rb`
- `stl_uniform_` — SIDL `STL_URc` — `[.COP] [.SZ_U8_S8_U16_S16_32_64_128] [ Ra + UniformRa_URc + Ra_offset ] , Rb`

### STS (3 classes)

- `sts__sImmOffset` — SIDL `STS` — `[.SZ_U8_S8_U16_S16_32_64_128] [ Ra [.STRIDE] + Ra_offset ] , Rb`
- `sts__uImmOffset` — SIDL `STS` — `[.SZ_U8_S8_U16_S16_32_64_128] [ RZ + Ra_offset ] , Rb`
- `sts_uniform_` — SIDL `STS_URc` — `[.SZ_U8_S8_U16_S16_32_64_128] [ Ra [.STRIDE] + UniformRa_URc + Ra_offset ] , Rb`

### MATCH (2 classes)

- `match__ALL` — SIDL `-` — `[.ALLOnly] [.MATCH_SZ] Pu , Rd , Ra`
- `match__ANY` — SIDL `-` — `[.ANYONLY] [.MATCH_SZ] Rd , Ra`

### QSPC (5 classes)

- `qspc__RaNonRZ` — SIDL `QSPC` — `[.E] [.QUERY_SPACE] Pu , Rd , [ Ra + Ra_offset ]`
- `qspc__RaRZ` — SIDL `QSPC` — `[.E] [.QUERY_SPACE] Pu , Rd , [ RZ + Ra_offset ]`
- `qspc_urb__Ra32` — SIDL `QSPC_URb` — `[.E] [.QUERY_SPACE] Pu , Rd , [ Ra [.U32ONLY] + UniformRa_URb + Ra_offset ]`
- `qspc_urb__Ra64` — SIDL `QSPC_URb` — `[.EONLY] [.QUERY_SPACE] Pu , Rd , [ Ra [.ONLY64] + UniformRa_URb + Ra_offset ]`
- `qspc_urb__RaRZ` — SIDL `QSPC_URb` — `[.E] [.QUERY_SPACE] Pu , Rd , [ RZ + UniformRa_URb + Ra_offset ]`

### ATOM (9 classes)

- `atom__RaNonRZ` — SIDL `ATOM` — `[.E] [.AtomsOp] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ Ra + Ra_offset ] , Rb`
- `atom__RaRZ` — SIDL `ATOM` — `[.E] [.AtomsOp] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ RZ + Ra_offset ] , Rb`
- `atom_cas__RaNonRZ_CAS` — SIDL `ATOM_CAS` — `[.E] [.CAS] [.COP] [.ATOMCASSZ] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ Ra + Ra_offset ] , Rb , Rc`
- `atom_cas__RaNonRZ_CAST` — SIDL `ATOM_CAS` — `[.E] [.CASTONLY] [.AtomsSPIN] [.COP] [.ATOMCASSZ] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ Ra + Ra_offset ] , Rb , Rc`
- `atom_cas__RaRZ_CAS` — SIDL `ATOM_CAS` — `[.E] [.CAS] [.COP] [.ATOMCASSZ] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ RZ + Ra_offset ] , Rb , Rc`
- `atom_cas__RaRZ_CAST` — SIDL `ATOM_CAS` — `[.E] [.CASTONLY] [.AtomsSPIN] [.COP] [.ATOMCASSZ] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ RZ + Ra_offset ] , Rb , Rc`
- `atom_uniform__Ra32` — SIDL `ATOM_URc` — `[.E] [.AtomsOp] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ Ra [.U32ONLY] + UniformRa_URc + Ra_offset ] , Rb`
- `atom_uniform__Ra64` — SIDL `ATOM_URc` — `[.EONLY] [.AtomsOp] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ Ra [.ONLY64] + UniformRa_URc + Ra_offset ] , Rb`
- `atom_uniform__RaRZ` — SIDL `ATOM_URc` — `[.E] [.AtomsOp] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ RZ + UniformRa_URc + Ra_offset ] , Rb`

### ATOMS (7 classes)

- `atoms__RaNonRZ` — SIDL `ATOMS` — `[.AtomsOp] [.ATOMSSIZE] Rd , [ Ra [.STRIDE] + Ra_offset ] , Rb`
- `atoms__RaRZ` — SIDL `ATOMS` — `[.AtomsOp] [.ATOMSSIZE] Rd , [ RZ + Ra_offset ] , Rb`
- `atoms_cas__RaNonRZ_CAS` — SIDL `ATOMS_CAS` — `[.CAS] [.ATOMSSIZE] Rd , [ Ra [.STRIDE] + Ra_offset ] , Rb , Rc`
- `atoms_cas__RaNonRZ_CAST` — SIDL `ATOMS_CAS` — `[.CASTONLY] [.AtomsSPIN] [.ATOMSSIZE] Rd , [ Ra [.STRIDE] + Ra_offset ] , Rb , Rc`
- `atoms_cas__RaRZ_CAS` — SIDL `ATOMS_CAS` — `[.CAS] [.ATOMSSIZE] Rd , [ RZ + Ra_offset ] , Rb , Rc`
- `atoms_cas__RaRZ_CAST` — SIDL `ATOMS_CAS` — `[.CASTONLY] [.AtomsSPIN] [.ATOMSSIZE] Rd , [ RZ + Ra_offset ] , Rb , Rc`
- `atoms_uniform_` — SIDL `ATOMS_URc` — `[.AtomsOp] [.ATOMSSIZE] Rd , [ Ra [.STRIDE] + UniformRa_URc + Ra_offset ] , Rb`

### ATOMG (7 classes)

- `atomg__RaNonRZ` — SIDL `ATOMG` — `[.E] [.ATOMGOP_DIST] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ Ra + Ra_offset ] , Rb`
- `atomg__RaRZ` — SIDL `ATOMG` — `[.E] [.ATOMGOP_DIST] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ RZ + Ra_offset ] , Rb`
- `atomg_cas__RaNonRZ` — SIDL `ATOMG_CAS` — `[.E] [.CAS] [.COP] [.ATOMCASSZ] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ Ra + Ra_offset ] , NonZeroRb , Rc`
- `atomg_cas__RaRZ` — SIDL `ATOMG_CAS` — `[.E] [.CAS] [.COP] [.ATOMCASSZ] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ RZ + Ra_offset ] , NonZeroRb , Rc`
- `atomg_uniform__Ra32` — SIDL `ATOMG_URc` — `[.E] [.ATOMGOP_DIST] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ Ra [.U32ONLY] + UniformRa_URc + Ra_offset ] , Rb`
- `atomg_uniform__Ra64` — SIDL `ATOMG_URc` — `[.EONLY] [.ATOMGOP_DIST] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ Ra [.ONLY64] + UniformRa_URc + Ra_offset ] , Rb`
- `atomg_uniform__RaRZ` — SIDL `ATOMG_URc` — `[.E] [.ATOMGOP_DIST] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] Pu , Rd , [ RZ + UniformRa_URc + Ra_offset ] , Rb`

### RED (5 classes)

- `red__RaNonRZ` — SIDL `RED` — `[.E] [.RedOp] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [ Ra + Ra_offset ] , Rb`
- `red__RaRZ` — SIDL `RED` — `[.E] [.RedOp] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [ RZ + Ra_offset ] , Rb`
- `red_uniform__Ra32` — SIDL `RED_URc` — `[.E] [.RedOp] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [ Ra [.U32ONLY] + UniformRa_URc + Ra_offset ] , Rb`
- `red_uniform__Ra64` — SIDL `RED_URc` — `[.EONLY] [.RedOp] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [ Ra [.ONLY64] + UniformRa_URc + Ra_offset ] , Rb`
- `red_uniform__RaRZ` — SIDL `RED_URc` — `[.E] [.RedOp] [.COP] [.REDATOMSIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [ RZ + UniformRa_URc + Ra_offset ] , Rb`

### CCTL (7 classes)

- `cctl__IVALL_WBALL_C_noSrc` — SIDL `CCTL` — `[.CONLY] [.COP_IVALL_IVALLP_WBALL_WBALLP]`
- `cctl__IVALL_WBALL_D_U_noSrc` — SIDL `CCTL` — `[.CACHE_D_U] [.COP_IVALL_IVALLP_WBALL_WBALLP]`
- `cctl__IVALL_WBALL_I_noSrc` — SIDL `CCTL` — `[.IONLY] [.COP_IVALL_IVALLP_WBALL_WBALLP]`
- `cctl__sImmOffset` — SIDL `CCTL` — `[.E] [.Cache] [.COP_PF1_PF2_WB_IV_RS] [ Ra + Ra_offset ]`
- `cctl__sUROffset` — SIDL `CCTL_URb` — `[.E] [.Cache] [.COP_PF1_PF2_WB_IV_RS] [ Ra + UniformRa_URb ]`
- `cctl__uImmOffset` — SIDL `CCTL` — `[.E] [.Cache] [.COP_PF1_PF2_WB_IV_RS] [ RZ + Ra_offset ]`
- `cctl__uUROffset` — SIDL `CCTL_URb` — `[.E] [.Cache] [.COP_PF1_PF2_WB_IV_RS] [ RZ + UniformRa_URb ]`

### CCTLL (5 classes)

- `cctll__IVALL_WBALL_D_U_noSrc` — SIDL `CCTLL` — `[.COP_IVALL_WBALL]`
- `cctll__Ra_RZ_UR` — SIDL `CCTLL_URb` — `[.COP_PF1_PF2_WB_IV_RS] [ RZ + UniformRa_URb ]`
- `cctll__Ra_nonRz_UR` — SIDL `CCTLL_URb` — `[.COP_PF1_PF2_WB_IV_RS] [ Ra + UniformRa_URb ]`
- `cctll__sImmOffset` — SIDL `CCTLL` — `[.COP_PF1_PF2_WB_IV_RS] [ Ra + Ra_offset ]`
- `cctll__uImmOffset` — SIDL `CCTLL` — `[.COP_PF1_PF2_WB_IV_RS] [ RZ + Ra_offset ]`

### ERRBAR (1 classes)

- `errbar_` — SIDL `-` — `(no operands)`

### MEMBAR (1 classes)

- `membar_` — SIDL `MOV_Imm` — `[.MEMBAR_SEM] [.MEMBAR_SCO] [.MEMBAR_MMIO]`

### CCTLT (4 classes)

- `cctlt__IVALL` — SIDL `CCTLT_Rb` — `[.IVALLONLY]`
- `cctlt__Rb` — SIDL `CCTLT_Rb` — `[.CCTLTOp] NonZeroRb`
- `cctlt__URb` — SIDL `CCTLT_URb` — `[.CCTLTOp] NonZeroURb`
- `cctlt__const` — SIDL `CCTLT_C` — `[.CCTLTOp] Sb_bank , Sb_offset`

### R2UR (2 classes)

- `r2ur__OR` — SIDL `-` — `[.ORONLY] Pu , URd , Ra`
- `r2ur__noOR` — SIDL `-` — `Pu , URd , Ra`

### S2UR (1 classes)

- `s2ur_` — SIDL `-` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , SpecialSRa`

### UBMSK (2 classes)

- `ubmsk__URURUR_URUR` — SIDL `UBMSK_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.CWMode] URd , URa , URb`
- `ubmsk__URuIUR_URI` — SIDL `UBMSK_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.CWMode] URd , URa , Sb`

### UBREV (2 classes)

- `ubrev__URURUR_URUR` — SIDL `UBREV_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , URb`
- `ubrev__URuIUR_URI` — SIDL `UBREV_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , Sb`

### UCLEA (2 classes)

- `uclea__Imm` — SIDL `UCLEA_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , UniformUPu , URa , Sb , constSizeU04`
- `uclea__URb` — SIDL `UCLEA_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , UniformUPu , URa , URb , constSizeU04`

### UFLO (2 classes)

- `uflo__URURUR_URURUR` — SIDL `UFLO_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.FMT] [.SH] URd , UniformUPu , [~] URb`
- `uflo__URuIUR_URuIR` — SIDL `UFLO_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.FMT] [.SH] URd , UniformUPu , Sb`

### UIADD3 (4 classes)

- `uiadd3__URURUR_URURUR` — SIDL `UIADD3_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , UniformUPu , UniformUPv , [-] URa , [-] URb , [-] URc`
- `uiadd3__URsIUR_RIR` — SIDL `UIADD3_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , UniformUPu , UniformUPv , [-] URa , Sb , [-] URc`
- `uiadd3_x__URURUR_URURUR` — SIDL `UIADD3_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.XONLY] URd , UniformUPu , UniformUPv , [~] URa , [~] URb , [~] URc , [!]UniformUPp , [!]UniformUPq`
- `uiadd3_x__URsIUR_RIR` — SIDL `UIADD3_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.XONLY] URd , UniformUPu , UniformUPv , [~] URa , Sb , [~] URc , [!]UniformUPp , [!]UniformUPq`

### UIADD3.64 (4 classes)

- `uiadd3_64__URURUR_URURUR` — SIDL `UIADD3_64_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , UniformUPu , UniformUPv , [-] URa , [-] URb , [-] URc`
- `uiadd3_64__URsIUR_RIR` — SIDL `UIADD3_64_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , UniformUPu , UniformUPv , [-] URa , Sb , [-] URc`
- `uiadd3_64_x__URURUR_URURUR` — SIDL `UIADD3_64_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.XONLY] URd , UniformUPu , UniformUPv , [~] URa , [~] URb , [~] URc , [!]UniformUPp , [!]UniformUPq`
- `uiadd3_64_x__URsIUR_RIR` — SIDL `UIADD3_64_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.XONLY] URd , UniformUPu , UniformUPv , [~] URa , Sb , [~] URc , [!]UniformUPp , [!]UniformUPq`

### UIMAD (10 classes)

- `uimad__URURUR_URURUR` — SIDL `UIMAD_URb_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LOOnly] [.FMT] URd , URa , URb , [-] URc`
- `uimad__URURsI_URURI` — SIDL `UIMAD_URb_Ic` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LOOnly] [.FMT] URd , URa , URb , Sc`
- `uimad__URsIUR_URIUR` — SIDL `UIMAD_Ib_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LOOnly] [.FMT] URd , URa , Sb , [-] URc`
- `uimad_wide__URURUR_URURUR` — SIDL `UIMAD_WIDE_URb_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.WIDEONLY] [.FMT] URd , UniformUPu , URa , URb , [-] URc`
- `uimad_wide__URsIUR_URIUR` — SIDL `UIMAD_WIDE_Ib_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.WIDEONLY] [.FMT] URd , UniformUPu , URa , Sb , [-] URc`
- `uimad_wide_x__URURUR_URURUR` — SIDL `UIMAD_WIDE_URb_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.WIDEONLY] [.FMT] [.XONLY] URd , UniformUPu , URa , URb , [~] URc , [!]UniformUPp`
- `uimad_wide_x__URsIUR_URIUR` — SIDL `UIMAD_WIDE_Ib_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.WIDEONLY] [.FMT] [.XONLY] URd , UniformUPu , URa , Sb , [~] URc , [!]UniformUPp`
- `uimad_x__URURUR_URURUR` — SIDL `UIMAD_URb_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LOOnly] [.FMT] [.XONLY] URd , URa , URb , [~] URc , [!]UniformUPp`
- `uimad_x__URURsI_URURI` — SIDL `UIMAD_URb_Ic` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LOOnly] [.FMT] [.XONLY] URd , URa , URb , Sc , [!]UniformUPp`
- `uimad_x__URsIUR_URIUR` — SIDL `UIMAD_Ib_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LOOnly] [.FMT] [.XONLY] URd , URa , Sb , [~] URc , [!]UniformUPp`

### UISETP (4 classes)

- `uisetp__URURUR_URURUR` — SIDL `UISETP_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.ICmpAll] [.FMT] [.Bop] UniformUPu , UniformUPv , URa , URb , [!]UniformUPp`
- `uisetp__URsIUR_URIR` — SIDL `UISETP_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.ICmpAll] [.FMT] [.Bop] UniformUPu , UniformUPv , URa , Sb , [!]UniformUPp`
- `uisetp_optional_upr__URURUR_URURUR` — SIDL `UISETP_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.ICmpAll] [.FMT] [.Bop] [.EXONLY] UniformUPu , UniformUPv , URa , URb , [!]UniformUPp , [!]UniformUPr`
- `uisetp_optional_upr__URsIUR_URIR` — SIDL `UISETP_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.ICmpAll] [.FMT] [.Bop] [.EXONLY] UniformUPu , UniformUPv , URa , Sb , [!]UniformUPp , [!]UniformUPr`

### ULDC (5 classes)

- `uldc_const__RCR` — SIDL `ULDC_Cb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.SZ_U8_S8_U16_S16_32_64] URd , c[bank][addr]`
- `uldc_const__RCxR` — SIDL `ULDC_CXb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.SZ_U8_S8_U16_S16_32_64] URd , c[bank][addr]`
- `uldc_imm_` — SIDL `ULDC_CXbVA` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.SZ_U8_S8_U16_S16_32_64] URd , [ ZeroURa + Sa_offset ]`
- `uldc_ur_offs_` — SIDL `ULDC_CXbVA` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.SZ_U8_S8_U16_S16_32_64] URd , [ NonZeroURa + Sa_offset ] , [!]UniformUPx`
- `uldc_ur_offset_` — SIDL `ULDC_CbURaOffs` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.SZ_U8_S8_U16_S16_32_64] URd , c[bank][addr]`

### ULEA (14 classes)

- `ulea_hi_imm__RRuI_RRI` — SIDL `ULEA_URb_Ic` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.HIONLY_lea] URd , UniformUPu , [-] URa , URb , Sc , scaleU5`
- `ulea_hi_imm__RuIR_URIR` — SIDL `ULEA_Ib_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.HIONLY_lea] URd , UniformUPu , [-] URa , Sb , URc , scaleU5`
- `ulea_hi_imm_sx32__RuIR_URIUR` — SIDL `ULEA_Ib_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.HIONLY_lea] [.SX32ONLY] URd , UniformUPu , [-] URa , Sb , scaleU5`
- `ulea_hi_imm_sx32_x__RuIR_URIUR` — SIDL `ULEA_Ib_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.HIONLY_lea] [.XONLY] [.SX32ONLY] URd , UniformUPu , [~] URa , Sb , scaleU5 , [!]UniformUPp`
- `ulea_hi_imm_x__RRuI_RRI` — SIDL `ULEA_URb_Ic` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.HIONLY_lea] [.XONLY] URd , UniformUPu , [~] URa , URb , Sc , scaleU5 , [!]UniformUPp`
- `ulea_hi_imm_x__RuIR_URIR` — SIDL `ULEA_Ib_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.HIONLY_lea] [.XONLY] URd , UniformUPu , [~] URa , Sb , URc , scaleU5 , [!]UniformUPp`
- `ulea_hi_noimm__URURUR_URURUR` — SIDL `ULEA_URb_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.HIONLY_lea] URd , UniformUPu , [-] URa , [-] URb , URc , scaleU5`
- `ulea_hi_noimm_sx32__URURUR_URURUR` — SIDL `ULEA_URb_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.HIONLY_lea] [.SX32ONLY] URd , UniformUPu , [-] URa , [-] URb , scaleU5`
- `ulea_hi_noimm_sx32_x__URURUR_URURUR` — SIDL `ULEA_URb_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.HIONLY_lea] [.XONLY] [.SX32ONLY] URd , UniformUPu , [~] URa , [~] URb , scaleU5 , [!]UniformUPp`
- `ulea_hi_noimm_x__URURUR_URURUR` — SIDL `ULEA_URb_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.HIONLY_lea] [.XONLY] URd , UniformUPu , [~] URa , [~] URb , URc , scaleU5 , [!]UniformUPp`
- `ulea_lo_imm__URuIUR_URIUR` — SIDL `ULEA_Ib_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LOOnly] URd , UniformUPu , [-] URa , Sb , scaleU5`
- `ulea_lo_imm_x__URuIUR_URIUR` — SIDL `ULEA_Ib_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LOOnly] [.XONLY] URd , UniformUPu , [~] URa , Sb , scaleU5 , [!]UniformUPp`
- `ulea_lo_noimm__URURUR_URURUR` — SIDL `ULEA_URb_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LOOnly] URd , UniformUPu , [-] URa , [-] URb , scaleU5`
- `ulea_lo_noimm_x__URURUR_URURUR` — SIDL `ULEA_URb_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LOOnly] [.XONLY] URd , UniformUPu , [~] URa , [~] URb , scaleU5 , [!]UniformUPp`

### ULOP3 (2 classes)

- `ulop3_lut__URURUR_URURUR` — SIDL `ULOP3_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LUTOnly] [.LOP_POP] UniformUPu , URd , URa , URb , URc , imm8 , [!]UniformUPp`
- `ulop3_lut__URuIUR_URIR` — SIDL `ULOP3_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LUTOnly] [.LOP_POP] UniformUPu , URd , URa , Sb , URc , imm8 , [!]UniformUPp`

### UMOV (2 classes)

- `umov__UI` — SIDL `UMOV_Imm` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , Sb`
- `umov__UR` — SIDL `UMOV_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , URb`

### UP2UR (2 classes)

- `up2ur__Imm` — SIDL `UP2UR_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.B3B0] URd , UPRONLY:UPR , URa , Sb`
- `up2ur__URb` — SIDL `UP2UR_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.B3B0] URd , UPRONLY:UPR , URa , URb`

### UPLOP3 (4 classes)

- `uplop3_lut_2out_` — SIDL `UPLOP3_0` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LUTOnly] UniformUPu , UniformUPv , [!]UniformUPp , [!]UniformUPq , [!]UniformUPr , uimm8 , vimm8`
- `uplop3_lut_2out_1reg__URURUR` — SIDL `UPLOP3_1_UR` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LUTOnly] UniformUPu , UniformUPv , [!]UniformUPp , URb [.SIGNONLY] , [!]UniformUPr , uimm8 , vimm8`
- `uplop3_lut_2out_2reg__URURUR` — SIDL `UPLOP3_2_UR` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LUTOnly] UniformUPu , UniformUPv , [!]UniformUPp , URb [.SIGNONLY] , URc [.SIGNONLY] , uimm8 , vimm8`
- `uplop3_lut_2out_3reg__URURUR` — SIDL `UPLOP3_3_UR` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.LUTOnly] UniformUPu , UniformUPv , URa [.SIGNONLY] , URb [.SIGNONLY] , URc [.SIGNONLY] , uimm8 , vimm8`

### UPOPC (2 classes)

- `upopc__URURUR_URUUR` — SIDL `UPOPC_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , [~] URb`
- `upopc__URuIUR_URIR` — SIDL `UPOPC_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , Sb`

### UPRMT (2 classes)

- `uprmt__URIUR` — SIDL `UPRMT_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.IDXOnly] URd , URa , Sb , URc`
- `uprmt__URURUR` — SIDL `UPRMT_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.IDXOnly] URd , URa , URb , URc`

### UR2UP (2 classes)

- `ur2up__Imm` — SIDL `UR2UP_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode UPRONLY:UPR , URa [.B3B0] , Sb`
- `ur2up__URb` — SIDL `UR2UP_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode UPRONLY:UPR , URa [.B3B0] , URb`

### USEL (2 classes)

- `usel__URURUR_UUU` — SIDL `USEL_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , URa , URb , [!]UniformUPp`
- `usel__URuIUR_URIR` — SIDL `USEL_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode URd , URa , Sb , [!]UniformUPp`

### USGXT (2 classes)

- `usgxt__URURUR_UUU` — SIDL `USGXT_URb` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.CWMode] [.FMT] URd , URa , URb`
- `usgxt__URuIUR_URIR` — SIDL `USGXT_Ib` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.CWMode] [.FMT] URd , URa , Sb`

### USHF (3 classes)

- `ushf__URURUR_URURUR` — SIDL `USHF_URb_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.SDIR] [.CWMode] [.FMT_shf] [.HILO] URd , URa , URb , URc`
- `ushf__URURuI_URRI` — SIDL `USHF_URb_Ic` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.SDIR] [.CWMode] [.FMT_shf] [.HILO] URd , URa , URb , Sc`
- `ushf__URuIUR_URIR` — SIDL `USHF_Ib_URc` — `PREDICATE @[!]UniformPredicate(UPT):UPg Opcode [.SDIR] [.CWMode] [.FMT_shf] [.HILO] URd , URa , Sb , URc`

### VOTEU (1 classes)

- `voteu_` — SIDL `-` — `[.VoteOp] URd , UniformUPu , [!]Pp`

### TEX (10 classes)

- `tex_` — SIDL `TEX` — `[.F16RM] [.LODLC] [.AOFFI] [.DC] [.COP] [.NDV] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , bank5 , tsPtrIdx , paramA , wmsk`
- `tex_b_` — SIDL `TEX` — `[.BONLY] [.F16RM] [.LODLC] [.AOFFI] [.DC] [.COP] [.NDV] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , bank5 , tsPtrIdx , paramA , wmsk`
- `tex_b_noConst_` — SIDL `TEX_B_noConst` — `[.BONLY] [.F16RM] [.LODLC] [.AOFFI] [.DC] [.COP] [.NDV] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , paramA , wmsk`
- `tex_b_tid_` — SIDL `TEX_B` — `[.BONLY] [.F16RM] [.LODLC] [.AOFFI] [.DC] [.COP] [.NDV] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , bank5 , hdrtblbase6 , tid8 , paramA , wmsk`
- `tex_scr_` — SIDL `TEX` — `[.SCRONLY] [.F16RM] [.LODLC] [.AOFFI] [.DC] [.COP] [.NDV] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , bank5 , tsPtrIdx , paramA , wmsk`
- `tex_scr_b_` — SIDL `TEX` — `[.SCRONLY] [.BONLY] [.F16RM] [.LODLC] [.AOFFI] [.DC] [.COP] [.NDV] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , bank5 , tsPtrIdx , paramA , wmsk`
- `tex_scr_b_noConst_` — SIDL `TEX_B_noConst` — `[.SCRONLY] [.BONLY] [.F16RM] [.LODLC] [.AOFFI] [.DC] [.COP] [.NDV] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , paramA , wmsk`
- `tex_scr_b_tid_` — SIDL `TEX_B` — `[.SCRONLY] [.BONLY] [.F16RM] [.LODLC] [.AOFFI] [.DC] [.COP] [.NDV] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , bank5 , hdrtblbase6 , tid8 , paramA , wmsk`
- `tex_scr_urc_` — SIDL `TEX_URc` — `[.SCRONLY] [.F16RM] [.LODLC] [.AOFFI] [.DC] [.COP] [.NDV] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , NonZeroURc , tid8 , paramA , wmsk`
- `tex_urc_` — SIDL `TEX_URc` — `[.F16RM] [.LODLC] [.AOFFI] [.DC] [.COP] [.NDV] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , NonZeroURc , tid8 , paramA , wmsk`

### TLD (10 classes)

- `tld_` — SIDL `TLD` — `[.F16RM] [.LODLC_LL_LZ] [.AOFFI] [.COP] [.MS] [.CL] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D_3D:paramA , wmsk`
- `tld_b_` — SIDL `TLD` — `[.BONLY] [.F16RM] [.LODLC_LL_LZ] [.AOFFI] [.COP] [.MS] [.CL] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D_3D:paramA , wmsk`
- `tld_b_noConst_` — SIDL `TLD_B_noConst` — `[.BONLY] [.F16RM] [.LODLC_LL_LZ] [.AOFFI] [.COP] [.MS] [.CL] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D_3D:paramA , wmsk`
- `tld_b_tid_` — SIDL `TLD_B` — `[.BONLY] [.F16RM] [.LODLC_LL_LZ] [.AOFFI] [.COP] [.MS] [.CL] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , bank5 , hdrtblbase6 , tid8 , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D_3D:paramA , wmsk`
- `tld_scr_` — SIDL `TLD` — `[.SCRONLY] [.F16RM] [.LODLC_LL_LZ] [.AOFFI] [.COP] [.MS] [.CL] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D_3D:paramA , wmsk`
- `tld_scr_b_` — SIDL `TLD` — `[.SCRONLY] [.BONLY] [.F16RM] [.LODLC_LL_LZ] [.AOFFI] [.COP] [.MS] [.CL] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D_3D:paramA , wmsk`
- `tld_scr_b_noConst_` — SIDL `TLD_B_noConst` — `[.SCRONLY] [.BONLY] [.F16RM] [.LODLC_LL_LZ] [.AOFFI] [.COP] [.MS] [.CL] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D_3D:paramA , wmsk`
- `tld_scr_b_tid_` — SIDL `TLD_B` — `[.SCRONLY] [.BONLY] [.F16RM] [.LODLC_LL_LZ] [.AOFFI] [.COP] [.MS] [.CL] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , bank5 , hdrtblbase6 , tid8 , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D_3D:paramA , wmsk`
- `tld_scr_urc_` — SIDL `TLD_URc` — `[.SCRONLY] [.F16RM] [.LODLC_LL_LZ] [.AOFFI] [.COP] [.MS] [.CL] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , NonZeroURc , tid8 , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D_3D:paramA , wmsk`
- `tld_urc_` — SIDL `TLD_URc` — `[.F16RM] [.LODLC_LL_LZ] [.AOFFI] [.COP] [.MS] [.CL] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , NonZeroURc , tid8 , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D_3D:paramA , wmsk`

### TLD4 (10 classes)

- `tld4_` — SIDL `TLD4` — `[.TexComp] [.F16RM] [.TOFF] [.DC] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_CUBE_ARRAY_CUBE_2D:paramA , wmsk`
- `tld4_b_` — SIDL `TLD4` — `[.TexComp] [.BONLY] [.F16RM] [.TOFF] [.DC] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_CUBE_ARRAY_CUBE_2D:paramA , wmsk`
- `tld4_b_noConst_` — SIDL `TLD4_B_noConst` — `[.TexComp] [.BONLY] [.F16RM] [.TOFF] [.DC] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , PARAMA_ARRAY_2D_CUBE_ARRAY_CUBE_2D:paramA , wmsk`
- `tld4_b_tid_` — SIDL `TLD4_B` — `[.TexComp] [.BONLY] [.F16RM] [.TOFF] [.DC] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , bank5 , hdrtblbase6 , tid8 , PARAMA_ARRAY_2D_CUBE_ARRAY_CUBE_2D:paramA , wmsk`
- `tld4_scr_` — SIDL `TLD4` — `[.SCRONLY] [.TexComp] [.F16RM] [.TOFF] [.DC] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_CUBE_ARRAY_CUBE_2D:paramA , wmsk`
- `tld4_scr_b_` — SIDL `TLD4` — `[.SCRONLY] [.TexComp] [.BONLY] [.F16RM] [.TOFF] [.DC] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_CUBE_ARRAY_CUBE_2D:paramA , wmsk`
- `tld4_scr_b_noConst_` — SIDL `TLD4_B_noConst` — `[.SCRONLY] [.TexComp] [.BONLY] [.F16RM] [.TOFF] [.DC] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , PARAMA_ARRAY_2D_CUBE_ARRAY_CUBE_2D:paramA , wmsk`
- `tld4_scr_b_tid_` — SIDL `TLD4_B` — `[.SCRONLY] [.TexComp] [.BONLY] [.F16RM] [.TOFF] [.DC] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , NonZeroRb , bank5 , hdrtblbase6 , tid8 , PARAMA_ARRAY_2D_CUBE_ARRAY_CUBE_2D:paramA , wmsk`
- `tld4_scr_urc_` — SIDL `TLD4_URc` — `[.SCRONLY] [.TexComp] [.F16RM] [.TOFF] [.DC] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , NonZeroURc , tid8 , PARAMA_ARRAY_2D_CUBE_ARRAY_CUBE_2D:paramA , wmsk`
- `tld4_urc_` — SIDL `TLD4_URc` — `[.TexComp] [.F16RM] [.TOFF] [.DC] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , NonZeroURc , tid8 , PARAMA_ARRAY_2D_CUBE_ARRAY_CUBE_2D:paramA , wmsk`

### TMML (5 classes)

- `tmml_` — SIDL `TMML` — `[.LODOnly] [.NDV] [.NODEP] Rd2 , Rd , Ra , Rb , bank5 , tsPtrIdx , paramA , wmsk`
- `tmml_b_` — SIDL `TMML` — `[.BONLY] [.LODOnly] [.NDV] [.NODEP] Rd2 , Rd , Ra , NonZeroRb , bank5 , tsPtrIdx , paramA , wmsk`
- `tmml_b_noConst_` — SIDL `TMML_B_noConst` — `[.BONLY] [.LODOnly] [.NDV] [.NODEP] Rd2 , Rd , Ra , NonZeroRb , paramA , wmsk`
- `tmml_b_tid_` — SIDL `TMML_B` — `[.BONLY] [.LODOnly] [.NDV] [.NODEP] Rd2 , Rd , Ra , NonZeroRb , bank5 , hdrtblbase6 , tid8 , paramA , wmsk`
- `tmml_urc_` — SIDL `TMML_URc` — `[.LODOnly] [.NDV] [.NODEP] Rd2 , Rd , Ra , Rb , NonZeroURc , tid8 , paramA , wmsk`

### TXD (5 classes)

- `txd_` — SIDL `TXD` — `[.F16RM] [.LC] [.AOFFI] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D:paramA , wmsk`
- `txd_b_` — SIDL `TXD` — `[.BONLY] [.F16RM] [.LC] [.AOFFI] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , bank5 , tsPtrIdx , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D:paramA , wmsk`
- `txd_b_noConst_` — SIDL `TXD_B_noConst` — `[.BONLY] [.F16RM] [.LC] [.AOFFI] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D:paramA , wmsk`
- `txd_b_tid_` — SIDL `TXD_B` — `[.BONLY] [.F16RM] [.LC] [.AOFFI] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , bank5 , hdrtblbase6 , tid8 , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D:paramA , wmsk`
- `txd_urc_` — SIDL `TXD_URc` — `[.F16RM] [.LC] [.AOFFI] [.COP] [.NODEP] Pu , Rd2 , Rd , Ra , Rb , NonZeroURc , tid8 , PARAMA_ARRAY_2D_ARRAY_1D_2D_1D:paramA , wmsk`

### TXQ (5 classes)

- `txq_` — SIDL `TXQ` — `[.NODEP] Rd2 , Rd , Ra , TXQQUERY:query , bank5 , tsPtrIdx , wmsk`
- `txq_b_` — SIDL `TXQ` — `[.BONLY] [.NODEP] Rd2 , Rd , Ra , TXQQUERY:query , bank5 , tsPtrIdx , wmsk`
- `txq_b_noConst_` — SIDL `TXQ_B_noConst` — `[.BONLY] [.NODEP] Rd2 , Rd , Ra , TXQQUERY:query , wmsk`
- `txq_b_tid_` — SIDL `TXQ_B` — `[.BONLY] [.NODEP] Rd2 , Rd , Ra , TXQQUERY:query , bank5 , hdrtblbase6 , tid8 , wmsk`
- `txq_urc_` — SIDL `TXQ_URc` — `[.NODEP] Rd2 , Rd , Ra , TXQQUERY:query , NonZeroURc , tid8 , wmsk`

### SUATOM (8 classes)

- `suatom_cas_imm_` — SIDL `SUATOM_I_CAS` — `[.DOnly] [.BA] [.Dim1] [.CAS] [.COP] [.ATOMCASSZ] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , Rb , bank5 , tsPtrIdx`
- `suatom_cas_reg_` — SIDL `SUATOM_R_CAS` — `[.DOnly] [.BA] [.Dim1] [.CAS] [.COP] [.ATOMCASSZ] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , Rb , NonZeroRc`
- `suatom_cas_tid_` — SIDL `SUATOM_TID_CAS` — `[.DOnly] [.BA] [.Dim1] [.CAS] [.COP] [.ATOMCASSZ] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , Rb , bank5 , hdrtblbase6 , tid8`
- `suatom_cas_urc_` — SIDL `SUATOM_URb_CAS` — `[.DOnly] [.BA] [.Dim1] [.CAS] [.COP] [.ATOMCASSZ] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , Rb , URc , tid8`
- `suatom_imm_` — SIDL `SUATOM_I` — `[.DOnly] [.BA] [.Dim1] [.AtomsOp] [.COP] [.SURFACESIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , Rb , bank5 , tsPtrIdx`
- `suatom_reg_` — SIDL `SUATOM_R` — `[.DOnly] [.BA] [.Dim1] [.AtomsOp] [.COP] [.SURFACESIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , Rb , NonZeroRc`
- `suatom_tid_` — SIDL `SUATOM_TID` — `[.DOnly] [.BA] [.Dim1] [.AtomsOp] [.COP] [.SURFACESIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , Rb , bank5 , hdrtblbase6 , tid8`
- `suatom_urc_` — SIDL `SUATOM_URb` — `[.DOnly] [.BA] [.Dim1] [.AtomsOp] [.COP] [.SURFACESIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , Rb , URc , tid8`

### SULD (8 classes)

- `suld_d_imm_` — SIDL `SULD_D_I` — `[.DOnly] [.BA] [.Dim1] [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , bank5 , tsPtrIdx`
- `suld_d_reg_` — SIDL `SULD_D_R` — `[.DOnly] [.BA] [.Dim1] [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , NonZeroRc`
- `suld_d_tid_` — SIDL `SULD_D_TID` — `[.DOnly] [.BA] [.Dim1] [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , bank5 , hdrtblbase6 , tid8`
- `suld_d_urc_` — SIDL `SULD_D_URb` — `[.DOnly] [.BA] [.Dim1] [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.Clamp1] Pu , Rd , [ Ra ] , URc , tid8`
- `suld_p_imm_` — SIDL `SULD_P_I` — `[.PONLY] [.Dim1] [.COP] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.RGBA] [.Clamp1] Pu , Rd , [ Ra ] , bank5 , tsPtrIdx`
- `suld_p_reg_` — SIDL `SULD_P_R` — `[.PONLY] [.Dim1] [.COP] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.RGBA] [.Clamp1] Pu , Rd , [ Ra ] , NonZeroRc`
- `suld_p_tid_` — SIDL `SULD_P_TID` — `[.PONLY] [.Dim1] [.COP] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.RGBA] [.Clamp1] Pu , Rd , [ Ra ] , bank5 , hdrtblbase6 , tid8`
- `suld_p_urc_` — SIDL `SULD_P_URb` — `[.PONLY] [.Dim1] [.COP] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.RGBA] [.Clamp1] Pu , Rd , [ Ra ] , URc , tid8`

### SURED (4 classes)

- `sured_imm_` — SIDL `SURED_I` — `[.DOnly] [.BA] [.Dim1] [.RedOp] [.COP] [.SURFACESIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] [ Ra ] , Rb , bank5 , tsPtrIdx`
- `sured_reg_` — SIDL `SURED_R` — `[.DOnly] [.BA] [.Dim1] [.RedOp] [.COP] [.SURFACESIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] [ Ra ] , Rb , NonZeroRc`
- `sured_tid_` — SIDL `SURED_TID` — `[.DOnly] [.BA] [.Dim1] [.RedOp] [.COP] [.SURFACESIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] [ Ra ] , Rb , bank5 , hdrtblbase6 , tid8`
- `sured_urc_` — SIDL `SURED_URb` — `[.DOnly] [.BA] [.Dim1] [.RedOp] [.COP] [.SURFACESIZE] [.SEM_WEAK_STRONG] [.SCO] [.PRIVATE] [.Clamp1] [ Ra ] , Rb , URc , tid8`

### SUST (8 classes)

- `sust_d_imm_` — SIDL `SUST_D_I` — `[.DOnly] [.BA] [.Dim1] [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.Clamp1] [ Ra ] , Rb , bank5 , tsPtrIdx`
- `sust_d_reg_` — SIDL `SUST_D_R` — `[.DOnly] [.BA] [.Dim1] [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.Clamp1] [ Ra ] , Rb , NonZeroRc`
- `sust_d_tid_` — SIDL `SUST_D_TID` — `[.DOnly] [.BA] [.Dim1] [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.Clamp1] [ Ra ] , Rb , bank5 , hdrtblbase6 , tid8`
- `sust_d_urc_` — SIDL `SUST_D_URb` — `[.DOnly] [.BA] [.Dim1] [.COP] [.SZ_U8_S8_U16_S16_32_64_128] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.Clamp1] [ Ra ] , Rb , URc , tid8`
- `sust_p_imm_` — SIDL `SUST_P_I` — `[.PONLY] [.Dim1] [.COP] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.RGBA] [.Clamp1] [ Ra ] , Rb , bank5 , tsPtrIdx`
- `sust_p_reg_` — SIDL `SUST_P_R` — `[.PONLY] [.Dim1] [.COP] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.RGBA] [.Clamp1] [ Ra ] , Rb , NonZeroRc`
- `sust_p_tid_` — SIDL `SUST_P_TID` — `[.PONLY] [.Dim1] [.COP] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.RGBA] [.Clamp1] [ Ra ] , Rb , bank5 , hdrtblbase6 , tid8`
- `sust_p_urc_` — SIDL `SUST_P_URb` — `[.PONLY] [.Dim1] [.COP] [.SEM_WEAK_STRONG_MMIO] [.SCO] [.PRIVATE] [.RGBA] [.Clamp1] [ Ra ] , Rb , URc , tid8`

### BMOV (14 classes)

- `bmov_clear__Rd` — SIDL `BMOV_clear_Rd` — `[.ONLY32] [.CLEAR_DIST] Rd , CBU_STATE_DIST:cbu_state`
- `bmov_clear_barrier_` — SIDL `BMOV_clear_Bd` — `[.ONLY32] [.CLEARONLY] BD:barReg , BD:Ba`
- `bmov_clear_bd__Bd` — SIDL `BMOV_clear_Bd` — `[.ONLY32] BD:barReg , CBU_STATE_NONBAR_DIST:cbu_state`
- `bmov_dst64__C` — SIDL `BMOV_dst64_C` — `[.ONLY64_bmov] ATEXIT_PCONLY:atexit_pc , c[bank][addr]`
- `bmov_dst64__CX` — SIDL `BMOV_dst64_CXb` — `[.ONLY64_bmov] ATEXIT_PCONLY:atexit_pc , c[bank][addr]`
- `bmov_dst64__I` — SIDL `BMOV_dst64_I` — `[.ONLY64_bmov] ATEXIT_PCONLY:atexit_pc , Sb`
- `bmov_dst64__R` — SIDL `BMOV_dst64_R` — `[.ONLY64_bmov] ATEXIT_PCONLY:atexit_pc , Rb`
- `bmov_dst64__UR` — SIDL `BMOV_dst64_URb` — `[.ONLY64_bmov] ATEXIT_PCONLY:atexit_pc , URb`
- `bmov_pquad__RCR` — SIDL `BMOV_pquad_C` — `[.ONLY32] [.PQUAD] CBU_STATE_DIST:cbu_state , c[bank][addr]`
- `bmov_pquad__RCXR` — SIDL `BMOV_pquad_CXb` — `[.ONLY32] [.PQUAD] CBU_STATE_DIST:cbu_state , c[bank][addr]`
- `bmov_pquad__RIR` — SIDL `BMOV_pquad_I` — `[.ONLY32] [.PQUAD] CBU_STATE_DIST:cbu_state , Sb`
- `bmov_pquad__RRR` — SIDL `BMOV_pquad_R` — `[.ONLY32] [.PQUAD] CBU_STATE_DIST:cbu_state , Rb`
- `bmov_pquad__RUR` — SIDL `BMOV_pquad_URb` — `[.ONLY32] [.PQUAD] CBU_STATE_DIST:cbu_state , URb`
- `bmov_pquad_bar__RBR` — SIDL `BMOV_pquad_B` — `[.ONLY32] [.PQUAD] CBU_STATE_DIST:cbu_state , BD:barReg`

### BPT (2 classes)

- `bpt__WAIT` — SIDL `-` — `[.BPT_PAUSE_TRAP_PAUSE_QUIET] Sb`
- `bpt__noWAIT` — SIDL `-` — `[.BPT_INT_DRAIN] Sb`

### BRA (1 classes)

- `bra_` — SIDL `-` — `[.DEPTH] [.COND] [!]Pp , RsImm`

### BREAK (1 classes)

- `break_inst_` — SIDL `-` — `[!]Pp , BD:barReg`

### BRX (1 classes)

- `brx_` — SIDL `-` — `[.DEPTH] [!]Pp , Ra Ra_offset`

### BRXU (1 classes)

- `brxu_` — SIDL `-` — `[.DEPTH] [.COND] [!]Pp , URa UR_offset`

### BSSY (1 classes)

- `bssy_` — SIDL `-` — `[!]Pp , BD:barReg , RSa`

### BSYNC (1 classes)

- `bsync_` — SIDL `-` — `[!]Pp , BD:barReg`

### CALL (7 classes)

- `call_abs__RCR` — SIDL `CALL_ABS_C` — `[.ABSONLY] [.CALL_DEPTH] [!]Pp , c[bank][addr]`
- `call_abs__RIR` — SIDL `CALL_ABS_I` — `[.ABSONLY] [.CALL_DEPTH] [!]Pp , Sa`
- `call_abs__RRR` — SIDL `CALL_ABS_R` — `[.ABSONLY] [.CALL_DEPTH] [!]Pp , Ra Ra_offset`
- `call_abs__URIR` — SIDL `CALL_ABS_URa` — `[.ABSONLY] [.CALL_DEPTH] [!]Pp , URa Sa_offset`
- `call_rel__RIR` — SIDL `CALL_REL_I` — `[.RelOpt] [.CALL_DEPTH] [!]Pp , RSa`
- `call_rel__RRR` — SIDL `CALL_REL_R` — `[.RelOpt] [.CALL_DEPTH] [!]Pp , Ra RRa_offset`
- `call_rel__URIR` — SIDL `CALL_REL_URa` — `[.RelOpt] [.CALL_DEPTH] [!]Pp , URa RSa_offset`

### EXIT (1 classes)

- `exit_` — SIDL `-` — `[.EXIT_MODE] [.NO_ATEXIT] [!]Pp`

### JMP (2 classes)

- `jmp_const_` — SIDL `JMP_C` — `[.DEPTH] [.COND] [!]Pp , c[bank][addr]`
- `jmp_imm_` — SIDL `JMP_I` — `[.DEPTH] [.COND] [!]Pp , Sa`

### JMX (1 classes)

- `jmx_` — SIDL `-` — `[.DEPTH] [!]Pp , Ra Ra_offset`

### JMXU (1 classes)

- `jmxu_` — SIDL `-` — `[.DEPTH] [.COND] [!]Pp , URa UR_offset`

### KILL (1 classes)

- `kill_` — SIDL `-` — `[!]Pp`

### NANOSLEEP (5 classes)

- `nanosleep__C` — SIDL `NANOSLEEP_C` — `[.RAND] [.OPTIONAL_WARP] [!]Pp , c[bank][addr]`
- `nanosleep__CX` — SIDL `NANOSLEEP_CXb` — `[.RAND] [.OPTIONAL_WARP] [!]Pp , c[bank][addr]`
- `nanosleep__I` — SIDL `NANOSLEEP_I` — `[.RAND] [.OPTIONAL_WARP] [!]Pp , Sb`
- `nanosleep__R` — SIDL `NANOSLEEP_R` — `[.RAND] [.OPTIONAL_WARP] [!]Pp , Rb`
- `nanosleep__U` — SIDL `NANOSLEEP_URb` — `[.RAND] [.OPTIONAL_WARP] [!]Pp , URb`

### RET (4 classes)

- `ret__ABS` — SIDL `RET` — `[.ABSONLY_ret] [.RET_DEPTH] [!]Pp , Ra Ra_offset`
- `ret__ABS_UR` — SIDL `RET_URa` — `[.ABSONLY_ret] [.RET_DEPTH] [!]Pp , URa Sa_offset`
- `ret__REL` — SIDL `RET` — `[.RELONLY] [.RET_DEPTH] [!]Pp , Ra RRa_offset`
- `ret__REL_UR` — SIDL `RET_URa` — `[.RELONLY] [.RET_DEPTH] [!]Pp , URa RSa_offset`

### RPCMOV (10 classes)

- `rpcmov_dstPc64__CXb` — SIDL `RPCMOV_dstPc64_CXb` — `[.ONLY64_bmov] RPCONLY:Rpc , c[bank][addr]`
- `rpcmov_dstPc64__Const` — SIDL `RPCMOV_dstPc64_C` — `[.ONLY64_bmov] RPCONLY:Rpc , c[bank][addr]`
- `rpcmov_dstPc64__Imm` — SIDL `RPCMOV_dstPc64_I` — `[.ONLY64_bmov] RPCONLY:Rpc , Sb`
- `rpcmov_dstPc64__URb` — SIDL `RPCMOV_dstPc64_URb` — `[.ONLY64_bmov] RPCONLY:Rpc , URb`
- `rpcmov_dstPc_` — SIDL `RPCMOV_dstPc` — `[.ONLY32] PC_REG:RpcN , Rb`
- `rpcmov_dstPc_CXb_` — SIDL `RPCMOV_dstPc_CXb` — `[.ONLY32] PC_REG:RpcN , c[bank][addr]`
- `rpcmov_dstPc_URb_` — SIDL `RPCMOV_dstPc_URb` — `[.ONLY32] PC_REG:RpcN , URb`
- `rpcmov_dstPc_const_` — SIDL `RPCMOV_dstPc_const` — `[.ONLY32] PC_REG:RpcN , c[bank][addr]`
- `rpcmov_dstPc_imm_` — SIDL `RPCMOV_dstPc_imm` — `[.ONLY32] PC_REG:RpcN , Sb`
- `rpcmov_srcPc_` — SIDL `RPCMOV_srcPc` — `[.ONLY32] Rd , PC_REG:RpcN`

### RTT (1 classes)

- `rtt_` — SIDL `-` — `(no operands)`

### WARPSYNC (5 classes)

- `warpsync__RCR` — SIDL `WARPSYNC_C` — `[!]Pp , c[bank][addr]`
- `warpsync__RCXR` — SIDL `WARPSYNC_CXb` — `[!]Pp , c[bank][addr]`
- `warpsync__RIR` — SIDL `WARPSYNC_Imm` — `[!]Pp , Sb`
- `warpsync__RRR` — SIDL `WARPSYNC_Rb` — `[!]Pp , Rb`
- `warpsync__RUR` — SIDL `WARPSYNC_URb` — `[!]Pp , URb`

### YIELD (1 classes)

- `yield_inst_` — SIDL `-` — `[!]Pp`

### B2R (3 classes)

- `b2r__BAR` — SIDL `-` — `[.BarmdBAR] Rd , barname`
- `b2r__RESULT` — SIDL `-` — `[.BarmdRESULT] Rd , Pu`
- `b2r__WARP` — SIDL `-` — `[.BarmdWARP] Rd`

### BAR (26 classes)

- `bar__ARV_II_II` — SIDL `BAR_Imm_Imm` — `[.BarArv] Sb , Sc`
- `bar__ARV_IR_IR` — SIDL `BAR_Imm_R` — `[.BarArv] Sb , Rc`
- `bar__ARV_RI_RI` — SIDL `BAR_R_Imm` — `[.BarArv] Rb , Sc`
- `bar__ARV_RR_RR` — SIDL `BAR_R` — `[.BarArv] Rb , Rc`
- `bar__RED_II_optionalCount_II` — SIDL `BAR_Imm_Imm` — `[.BarRED] [.Red] Sb , Sc , [!]Pp`
- `bar__RED_IR_optionalCount_IR` — SIDL `BAR_Imm_R` — `[.BarRED] [.Red] Sb , Rc , [!]Pp`
- `bar__RED_RI_optionalCount_RI` — SIDL `BAR_R_Imm` — `[.BarRED] [.Red] Rb , Sc , [!]Pp`
- `bar__RED_RR_RR` — SIDL `BAR_R` — `[.BarRED] [.Red] Rb , Rc , [!]Pp`
- `bar__RED_dfrBlk_II_optionalCount_II` — SIDL `BAR_Imm_Imm` — `[.BarRED] [.Red] [.DEFER_BLOCKINGONLY] Sb , Sc , [!]Pp`
- `bar__RED_dfrBlk_IR_optionalCount_IR` — SIDL `BAR_Imm_R` — `[.BarRED] [.Red] [.DEFER_BLOCKINGONLY] Sb , Rc , [!]Pp`
- `bar__RED_dfrBlk_RI_optionalCount_RI` — SIDL `BAR_R_Imm` — `[.BarRED] [.Red] [.DEFER_BLOCKINGONLY] Rb , Sc , [!]Pp`
- `bar__RED_dfrBlk_RR_RR` — SIDL `BAR_R` — `[.BarRED] [.Red] [.DEFER_BLOCKINGONLY] Rb , Rc , [!]Pp`
- `bar__SCAN_II_II` — SIDL `BAR_Imm_Imm` — `[.BarSCAN] Sb , Sc , [!]Pp`
- `bar__SCAN_IR_IR` — SIDL `BAR_Imm_R` — `[.BarSCAN] Sb , Rc , [!]Pp`
- `bar__SCAN_RI_RI` — SIDL `BAR_R_Imm` — `[.BarSCAN] Rb , Sc , [!]Pp`
- `bar__SCAN_RR_RR` — SIDL `BAR_R` — `[.BarSCAN] Rb , Rc , [!]Pp`
- `bar__SYNCALL_dfrBlk_noSrc_II` — SIDL `BAR_Imm_Imm` — `[.BarSYNCALL] [.DEFER_BLOCKINGONLY]`
- `bar__SYNCALL_noSrc_II` — SIDL `BAR_Imm_Imm` — `[.BarSYNCALL]`
- `bar__SYNC_II_optionalCount_II` — SIDL `BAR_Imm_Imm` — `[.BarSync] Sb , Sc`
- `bar__SYNC_IR_optionalCount_IR` — SIDL `BAR_Imm_R` — `[.BarSync] Sb , Rc`
- `bar__SYNC_RI_optionalCount_RI` — SIDL `BAR_R_Imm` — `[.BarSync] Rb , Sc`
- `bar__SYNC_RR_RR` — SIDL `BAR_R` — `[.BarSync] Rb , Rc`
- `bar__SYNC_dfrBlk_II_optionalCount_II` — SIDL `BAR_Imm_Imm` — `[.BarSync] [.DEFER_BLOCKINGONLY] Sb , Sc`
- `bar__SYNC_dfrBlk_IR_optionalCount_IR` — SIDL `BAR_Imm_R` — `[.BarSync] [.DEFER_BLOCKINGONLY] Sb , Rc`
- `bar__SYNC_dfrBlk_RI_optionalCount_RI` — SIDL `BAR_R_Imm` — `[.BarSync] [.DEFER_BLOCKINGONLY] Rb , Sc`
- `bar__SYNC_dfrBlk_RR_RR` — SIDL `BAR_R` — `[.BarSync] [.DEFER_BLOCKINGONLY] Rb , Rc`

### CS2R (1 classes)

- `cs2r_` — SIDL `-` — `[.QInteger] Rd , SpecialSRa`

### DEPBAR (2 classes)

- `depbar__LE` — SIDL `-` — `[.LEONLY] Scoreboard:sbidx , cnt , scoreboard_list`
- `depbar__noLE` — SIDL `-` — `scoreboard_list`

### GETLMEMBASE (1 classes)

- `getlmembase_` — SIDL `HADD2_Imm` — `Rd`

### LEPC (1 classes)

- `lepc_` — SIDL `LOP3_Imm` — `Rd`

### NOP (1 classes)

- `nop_` — SIDL `-` — `(no operands)`

### PMTRIG (1 classes)

- `pmtrig_` — SIDL `-` — `[!]Pp , imm`

### R2B (1 classes)

- `r2b_` — SIDL `-` — `[.MODE_BAR_WARP] barname , Rb`

### S2R (1 classes)

- `s2r_` — SIDL `-` — `Rd , SpecialSRa`

### SETCTAID (1 classes)

- `setctaid_` — SIDL `-` — `[.CTA_DIM] Ra`

### SETLMEMBASE (1 classes)

- `setlmembase_` — SIDL `-` — `Ra`

### VOTE (1 classes)

- `vote_` — SIDL `-` — `[.VoteOp] Rd , Pu , [!]Pp`

### AL2P (2 classes)

- `al2p__RaNonRZ` — SIDL `-` — `[.AIO] [.AInteger] Rd , Ra , Ra_offset`
- `al2p__RaRZ` — SIDL `-` — `[.AIO] [.AInteger] Rd , RZ , Ra_offset`

### ALD (6 classes)

- `ald_PHYS_` — SIDL `ALD` — `[.AIO] [.PHYSONLY] [.ONLY32] Rd , A:srcAttr[ Ra ] , Rb`
- `ald_UR__LOGICAL_URa_default` — SIDL `ALD_URb` — `[.AIO] [.AInteger] Rd , A:srcAttr[ URa + URa_offset ] , Rb`
- `ald_UR__PATCH_URa_P_RbRZ` — SIDL `ALD_URb` — `[.AIO] [.PONLY] [.AInteger] Rd , A:srcAttr[ URa + URa_offset ] , ZeroRb`
- `ald__LOGICAL_RaRZ_default` — SIDL `ALD` — `[.AIO] [.AInteger] Rd , A:srcAttr[ RZ + Ra_offset ] , Rb`
- `ald__PATCH_RaNonRZOffset_P_RbRZ` — SIDL `ALD` — `[.AIO] [.PONLY] [.AInteger] Rd , A:srcAttr[ Ra + Ra_offset ] , ZeroRb`
- `ald__PATCH_RaRZ_P_RbRZ` — SIDL `ALD` — `[.AIO] [.PONLY] [.AInteger] Rd , A:srcAttr[ RZ + Ra_offset ] , ZeroRb`

### AST (6 classes)

- `ast_PHYS_` — SIDL `AST` — `[.PHYSONLY] [.ONLY32] A:srcAttr[ Ra ] , Rb , Rc`
- `ast_UR__LOGICAL_URa` — SIDL `AST_URb` — `[.AInteger] A:srcAttr[ URa + URa_offset ] , Rb , Rc`
- `ast_UR__PATCH_RaRZ_URa` — SIDL `AST_URb` — `[.PONLY] [.AInteger] A:srcAttr[ URa + URa_offset ] , Rb , Rc`
- `ast__LOGICAL_RaRZ` — SIDL `AST` — `[.AInteger] A:srcAttr[ RZ + Ra_offset ] , Rb , Rc`
- `ast__PATCH_RaNonRZOffset` — SIDL `AST` — `[.PONLY] [.AInteger] A:srcAttr[ Ra + Ra_offset ] , Rb , ZeroRc`
- `ast__PATCH_RaRZ` — SIDL `AST` — `[.PONLY] [.AInteger] A:srcAttr[ RZ + Ra_offset ] , Rb , Rc`

### CSMTEST (1 classes)

- `csmtest_bop_` — SIDL `-` — `[.VOP] [.CCMP_DIST] [.Bop] Pu , Pv , Sa , [!]Pp`

### FOOTPRINT (10 classes)

- `footprint_` — SIDL `FOOTPRINT` — `[.MODE_FOOTPRINT] [.LODCTRL] [.LODLC] [.NDV] [.NODEP] Pu , NonZeroRd2 , NonZeroRd , Ra , Rb , bank5 , tsPtrIdx , PARAMA_2D_3D:paramA`
- `footprint_b_` — SIDL `FOOTPRINT` — `[.BONLY] [.MODE_FOOTPRINT] [.LODCTRL] [.LODLC] [.NDV] [.NODEP] Pu , NonZeroRd2 , NonZeroRd , Ra , NonZeroRb , bank5 , tsPtrIdx , PARAMA_2D_3D:paramA`
- `footprint_b_noConst_` — SIDL `FOOTPRINT_B_noConst` — `[.BONLY] [.MODE_FOOTPRINT] [.LODCTRL] [.LODLC] [.NDV] [.NODEP] Pu , NonZeroRd2 , NonZeroRd , Ra , NonZeroRb , PARAMA_2D_3D:paramA`
- `footprint_b_tid_` — SIDL `FOOTPRINT_B` — `[.BONLY] [.MODE_FOOTPRINT] [.LODCTRL] [.LODLC] [.NDV] [.NODEP] Pu , NonZeroRd2 , NonZeroRd , Ra , NonZeroRb , bank5 , hdrtblbase6 , tid8 , PARAMA_2D_3D:paramA`
- `footprint_scr_` — SIDL `FOOTPRINT` — `[.SCRONLY] [.TEXONLY] [.LODCTRL] [.LODLC] [.NDV] [.NODEP] Pu , NonZeroRd2 , NonZeroRd , Ra , Rb , bank5 , tsPtrIdx , PARAMA_2D_3D:paramA`
- `footprint_scr_b_` — SIDL `FOOTPRINT` — `[.SCRONLY] [.BONLY] [.TEXONLY] [.LODCTRL] [.LODLC] [.NDV] [.NODEP] Pu , NonZeroRd2 , NonZeroRd , Ra , NonZeroRb , bank5 , tsPtrIdx , PARAMA_2D_3D:paramA`
- `footprint_scr_b_noConst_` — SIDL `FOOTPRINT_B_noConst` — `[.SCRONLY] [.BONLY] [.TEXONLY] [.LODCTRL] [.LODLC] [.NDV] [.NODEP] Pu , NonZeroRd2 , NonZeroRd , Ra , NonZeroRb , PARAMA_2D_3D:paramA`
- `footprint_scr_b_tid_` — SIDL `FOOTPRINT_B` — `[.SCRONLY] [.BONLY] [.TEXONLY] [.LODCTRL] [.LODLC] [.NDV] [.NODEP] Pu , NonZeroRd2 , NonZeroRd , Ra , NonZeroRb , bank5 , hdrtblbase6 , tid8 , PARAMA_2D_3D:paramA`
- `footprint_scr_uniform_` — SIDL `FOOTPRINT_URc` — `[.SCRONLY] [.TEXONLY] [.LODCTRL] [.LODLC] [.NDV] [.NODEP] Pu , NonZeroRd2 , NonZeroRd , Ra , Rb , NonZeroURc , tid8 , PARAMA_2D_3D:paramA`
- `footprint_uniform_` — SIDL `FOOTPRINT_URc` — `[.MODE_FOOTPRINT] [.LODCTRL] [.LODLC] [.NDV] [.NODEP] Pu , NonZeroRd2 , NonZeroRd , Ra , Rb , NonZeroURc , tid8 , PARAMA_2D_3D:paramA`

### IDE (1 classes)

- `ide_` — SIDL `IDP_C` — `[.IDEAction] Sb`

### IPA (7 classes)

- `ipa_` — SIDL `IPA_Rb` — `[.MODE] [.MSI_CENTER_CENTROID] Rd , Pu , A:srcAttr[ attr ]`
- `ipa_offset__IPA_C` — SIDL `IPA_c` — `[.MODE] [.OFFSETONLY] Rd , Pu , A:srcAttr[ attr ] , c[bank][addr]`
- `ipa_offset__IPA_Ib` — SIDL `IPA_Imm` — `[.MODE] [.OFFSETONLY] Rd , Pu , A:srcAttr[ attr ] , Sb`
- `ipa_offset__IPA_Rb` — SIDL `IPA_Rb` — `[.MODE] [.OFFSETONLY] Rd , Pu , A:srcAttr[ attr ] , Rb`
- `ipa_ur_` — SIDL `IPA_URa_Rb` — `[.MODE] [.MSI_CENTER_CENTROID] Rd , Pu , A:srcAttr[ URa + URa_offset ]`
- `ipa_ur_offset__IPA_URa_Ib` — SIDL `IPA_URa_Ib` — `[.MODE] [.OFFSETONLY] Rd , Pu , A:srcAttr[ URa + URa_offset ] , Sb`
- `ipa_ur_offset__IPA_URa_Rb` — SIDL `IPA_URa_Rb` — `[.MODE] [.OFFSETONLY] Rd , Pu , A:srcAttr[ URa + URa_offset ] , Rb`

### ISBERD (1 classes)

- `isberd_` — SIDL `-` — `[.AIO] [.BASE] [.SKEW] [.ISBERD_SZ] Rd , [ Ra ]`

### ISBEWR (1 classes)

- `isbewr_` — SIDL `LEA_Imm_Rc` — `[.OONLY] [.ISBEWR_BASE] [.SKEW] [.ISBERD_SZ] [ Ra ] , Rb`

### LDTRAM (1 classes)

- `ldtram_` — SIDL `LDTRAM` — `[.MODE_ldtram] Rd , A:srcAttr[ URa + URa_offset ]`

### NANOTRAP (5 classes)

- `nanotrap__C` — SIDL `NANOTRAP_C` — `[.RAND] [!]Pp , c[bank][addr]`
- `nanotrap__CX` — SIDL `NANOTRAP_CXb` — `[.RAND] [!]Pp , c[bank][addr]`
- `nanotrap__I` — SIDL `NANOTRAP_I` — `[.RAND] [!]Pp , Sb`
- `nanotrap__R` — SIDL `NANOTRAP_R` — `[.RAND] [!]Pp , Rb`
- `nanotrap__U` — SIDL `NANOTRAP_URb` — `[.RAND] [!]Pp , URb`

### OUT (5 classes)

- `out__CUT` — SIDL `OUT_R` — `[.CUTONLY] Rd , Ra , ZeroRb`
- `out__EMIT_Imm` — SIDL `OUT_I` — `[.TYPE_EMIT_THEN_CUT_EMIT] Rd , Ra , Sb`
- `out__EMIT_Rb` — SIDL `OUT_R` — `[.TYPE_EMIT_THEN_CUT_EMIT] Rd , Ra , Rb`
- `out__EMIT_URb` — SIDL `OUT_URb` — `[.TYPE_EMIT_THEN_CUT_EMIT] Rd , Ra , URb`
- `out__FINAL` — SIDL `OUT_R` — `[.FINALONLY] Ra`

### PIXLD (1 classes)

- `pixld_` — SIDL `PLOP3_0` — `[.PIXLD_MODE] Rd , Pu`

### SCATTER (1 classes)

- `scatter_` — SIDL `UNPACK_Rb_Rc` — `[.MODE_scatter] [.IDXSIZE] Rd , Ra , Rb , Rc , vecidx , mask`

### TTUCCTL (1 classes)

- `ttucctl_` — SIDL `TTULD` — `[.IVALLONLY_ttucctl]`

### TTUGO (1 classes)

- `ttugo_` — SIDL `-` — `(no operands)`

### TTULD (1 classes)

- `ttuld_` — SIDL `TTULD` — `[.CLOSE] Pu , Rd2 , Rd , TTU:ttuAddr[ ImmU16 ]`

### TTUMACROFUSE (1 classes)

- `ttumacrofuse_` — SIDL `-` — `Sb`

### TTUOPEN (1 classes)

- `ttuopen_` — SIDL `-` — `[.DUAL]`

### TTUST (1 classes)

- `ttust_` — SIDL `-` — `TTU:ttuAddr[ ImmU16 ] , Rb , Rc`

## Appendix B. Special registers

The SM75 Rosetta specification contains 94 `SR_*` names. Names are listed here because they are operands to `S2R`, `S2UR`, `CS2R`, `R2B`, `B2R`, and related special-register instructions. Internal/performance registers are included for completeness; their availability and exact behavior depend on the SKU and driver.

| Special register | Meaning |
|---|---|
| `SR_AFFINITY` | Thread/CTA affinity mask. |
| `SR_BARRIERALLOC` | Barrier-allocation state special register. |
| `SR_C` | Generic special-register C value. |
| `SR_CIRCULARQUEUEENTRYADDRESSHIGH` | Internal/system special register; see the SM75 special-register code in nvdisasm/Rosetta. |
| `SR_CIRCULARQUEUEENTRYADDRESSLOW` | Internal/system special register; see the SM75 special-register code in nvdisasm/Rosetta. |
| `SR_CIRCULARQUEUEENTRYINDEX` | Internal/system special register; see the SM75 special-register code in nvdisasm/Rosetta. |
| `SR_CLOCK` | Clock counter special register base. |
| `SR_CLOCKHI` | High 32 bits of the per-SM clock counter. |
| `SR_CLOCKLO` | Low 32 bits of the per-SM clock counter. |
| `SR_CTAID.X` | CTA/block id within the grid, X dimension (`blockIdx.x`). |
| `SR_CTAID.Y` | CTA/block id within the grid, Y dimension. |
| `SR_CTAID.Z` | CTA/block id within the grid, Z dimension. |
| `SR_DIRECTCBEWRITEADDRESSHIGH` | Direct CBE write address, high. |
| `SR_DIRECTCBEWRITEADDRESSLOW` | Direct CBE write address, low. |
| `SR_DIRECTCBEWRITEENABLED` | Direct CBE write enable flag. |
| `SR_EQMASK` | Thread mask for lanes with id equal to the current lane. |
| `SR_ESR_PC` | Error-status PC low. |
| `SR_ESR_PC_HI` | Error-status PC high. |
| `SR_GEMASK` | Thread mask for lanes with id greater than or equal to the current lane. |
| `SR_GLOBALERRORSTATUS` | Global error status. |
| `SR_GLOBALTIMERHI` | High 32 bits of a global timer. |
| `SR_GLOBALTIMERLO` | Low 32 bits of a global timer. |
| `SR_GTMASK` | Thread mask for lanes with id greater than the current lane. |
| `SR_HWTASKID` | Hardware task id. |
| `SR_INVOCATION_ID` | Invocation id (shader/thread invocation identity). |
| `SR_INVOCATION_INFO` | Invocation information/state. |
| `SR_LANEID` | Thread lane id within the warp (0..31). |
| `SR_LEMASK` | Thread mask for lanes with id less than or equal to the current lane. |
| `SR_LMEMHIOFF` | Local-memory high offset/base. |
| `SR_LMEMLOSZ` | Local-memory low window size. |
| `SR_LTMASK` | Thread mask for lanes with id less than the current lane. |
| `SR_LWINHI` | Local-memory window descriptor/limit. |
| `SR_LWINLO` | Local-memory window descriptor/limit. |
| `SR_LWINSZ` | Local-memory window descriptor/limit. |
| `SR_MACHINE_ID_` | Machine id. |
| `SR_MULTIPASSSHADERINFO` | Multi-pass shader information. |
| `SR_NLATC` | Non-local/allocation tracking control special register (internal). |
| `SR_NTID` | Number of threads per CTA (base special register). |
| `SR_ORDERING_TICKET` | Ordering ticket for memory-ordering/async operations. |
| `SR_PM0` | Performance-monitor counter 0. |
| `SR_PM1` | Performance-monitor counter 1. |
| `SR_PM2` | Performance-monitor counter 2. |
| `SR_PM3` | Performance-monitor counter 3. |
| `SR_PM4` | Performance-monitor counter 4. |
| `SR_PM5` | Performance-monitor counter 5. |
| `SR_PM6` | Performance-monitor counter 6. |
| `SR_PM7` | Performance-monitor counter 7. |
| `SR_PM_HI0` | High word of performance-monitor counter HI0. |
| `SR_PM_HI1` | High word of performance-monitor counter HI1. |
| `SR_PM_HI2` | High word of performance-monitor counter HI2. |
| `SR_PM_HI3` | High word of performance-monitor counter HI3. |
| `SR_PM_HI4` | High word of performance-monitor counter HI4. |
| `SR_PM_HI5` | High word of performance-monitor counter HI5. |
| `SR_PM_HI6` | High word of performance-monitor counter HI6. |
| `SR_PM_HI7` | High word of performance-monitor counter HI7. |
| `SR_PRIM_TYPE` | Primitive type (graphics). |
| `SR_REGALLOC` | Register-allocation state special register. |
| `SR_SMEMBANKS` | Number of shared-memory banks/partitions. |
| `SR_SMEMSZ` | Shared-memory window size. |
| `SR_SM_SPA_VERSION` | SM shader-performance-architecture version. |
| `SR_SNAP_PM0` | Snapshotted performance-monitor counter 0. |
| `SR_SNAP_PM1` | Snapshotted performance-monitor counter 1. |
| `SR_SNAP_PM2` | Snapshotted performance-monitor counter 2. |
| `SR_SNAP_PM3` | Snapshotted performance-monitor counter 3. |
| `SR_SNAP_PM4` | Snapshotted performance-monitor counter 4. |
| `SR_SNAP_PM5` | Snapshotted performance-monitor counter 5. |
| `SR_SNAP_PM6` | Snapshotted performance-monitor counter 6. |
| `SR_SNAP_PM7` | Snapshotted performance-monitor counter 7. |
| `SR_SNAP_PM_HI0` | High word of snapshotted performance-monitor counter HI0. |
| `SR_SNAP_PM_HI1` | High word of snapshotted performance-monitor counter HI1. |
| `SR_SNAP_PM_HI2` | High word of snapshotted performance-monitor counter HI2. |
| `SR_SNAP_PM_HI3` | High word of snapshotted performance-monitor counter HI3. |
| `SR_SNAP_PM_HI4` | High word of snapshotted performance-monitor counter HI4. |
| `SR_SNAP_PM_HI5` | High word of snapshotted performance-monitor counter HI5. |
| `SR_SNAP_PM_HI6` | High word of snapshotted performance-monitor counter HI6. |
| `SR_SNAP_PM_HI7` | High word of snapshotted performance-monitor counter HI7. |
| `SR_SWINHI` | Shared-memory window descriptor/limit. |
| `SR_SWINLO` | Shared-memory window descriptor/limit. |
| `SR_SWINSZ` | Shared-memory window descriptor/limit. |
| `SR_THREAD_KILL` | Thread-kill state/flag. |
| `SR_TID` | Thread id within the CTA (base special register). |
| `SR_TID.X` | Thread id within the CTA, X dimension (the usual `threadIdx.x`). |
| `SR_TID.Y` | Thread id within the CTA, Y dimension. |
| `SR_TID.Z` | Thread id within the CTA, Z dimension. |
| `SR_TTU_TICKET_INFO` | Texture/tensor-unit traversal ticket information. |
| `SR_VARIABLE_RATE` | Internal/system special register; see the SM75 special-register code in nvdisasm/Rosetta. |
| `SR_VIRTCFG` | Virtualization configuration special register. |
| `SR_VIRTID` | Virtualization/context id. |
| `SR_VIRTUALENGINEID` | Virtual engine id. |
| `SR_VIRTUALSMID` | Virtual SM id. |
| `SR_WARPERRORSTATUS` | Warp error status. |
| `SR_WSCALEFACTOR_XY` | Reciprocal W scale factor, XY components (graphics). |
| `SR_WSCALEFACTOR_Z` | Reciprocal W scale factor, Z component (graphics). |
| `SR_Y_DIRECTION` | Screen-space Y direction flag (graphics). |

## Appendix C. Common modifier and compare vocabulary

The exact modifier spellings come from the per-class tables. The following vocabulary covers most hand-written SM75 code:

| Area | Values |
|---|---|
| FP rounding | `.RN` nearest, `.RM` floor, `.RP` ceil, `.RZ` toward zero |
| FP flush/saturation | `.FTZ`/`.FMZ`, `.SAT` |
| Integer compare | `.EQ`, `.NE`, `.LT`, `.LE`, `.GT`, `.GE`; `.U32`/`.S32` type; `.AND`/`.OR`/`.XOR` combine |
| Boolean combine | `.AND`, `.OR`, `.XOR`; predicate result registers `P0`–`P6` |
| Load/store width | `.U8`, `.S8`, `.U16`, `.S16`, `.32`, `.64`, `.128` |
| Memory scope | `.CTA`, `.GPU`, `.SYS` |
| Memory semantics | weak/strong/constant/MMIO forms; exact spelling depends on the memory instruction |
| Cache control | `.E` (extended/evict), `.COP` cache operation, `.LU` last-use/streaming hints |
| Shift | `.L`/`.R`, `.U32`/`.S32`/`.U64`/`.S64`, `.HI` |
| Conversion | source/destination types such as `.U32`, `.S32`, `.U64`, `.S64`, `.F16`, `.F32`, `.F64` |
| Warp shuffle | `.IDX`, `.UP`, `.DOWN`, `.BFLY` (or `.SHFL` mode) |
| Barrier | `.SYNC`, `.ARV`, `.RED`, `.DEFER_BLOCKING` |
| Memory ordering | `MEMBAR`/`CCTL` operands and scopes |
| Tensor core | shape/precision suffixes such as `.1688`, `.884`, `.F16`, `.F32`, `.TF32`, `.U8`, `.S8` |

## Appendix D. Writing and validating SM75 SASS

1. **Pick the exact class, not just the mnemonic.** `IADD3 R0, P0, R1, R2, R3` and `IADD3 R0, R1, c[0][0x10], R3` are different classes/operand forms. Use Appendix A to confirm which fields are present.

2. **Start from a known encoding.** For a new class, compile a tiny PTX/CUDA kernel with `ptxas -arch=sm_75` that produces the instruction, extract the 128 bits with `nvdisasm -hex`, and use that as the template. Change only operand fields whose positions you have verified.

3. **Set the control word explicitly.** Clear the stall/yield/scoreboard/reuse bits and write the fields you need; do not accidentally inherit a ptxas schedule that assumes a different register allocation.

4. **Respect long-latency dependencies.** Use scoreboards for `S2R`, loads, `MUFU`, conversions and texture/surface results. Use `IADD3.X`/`IMAD.X` carry chains only with enough stall between the producing and consuming instruction, or model the dependency explicitly.

5. **Manage convergence.** Emit `BSSY`/`BSYNC` (and usually `BMOV.32.CLEAR`) around divergent branches. A backward branch must target an instruction inside the current convergence region.

6. **Validate offline.** `nvdisasm -c -hex kernel.cubin` must decode every instruction and resolve every branch. Use `cuobjdump --dump-sass` as a second decoder. If either tool rejects the instruction, do not load it.

7. **Validate on the GPU.** Run a small known-output kernel first, then compare all values against a CPU reference. For this repository, `stream --sass --debug-hashes` is the fastest full HashX check.

8. **Remember relocation and metadata.** Kernel images need `.nv.info`/`.nv.info.<kernel>` (register count, parameter bank, parameter descriptors, exit instruction offsets), `.nv.constant0`, and a correct `.text` section with `sh_info` encoding the register count. A valid instruction stream in the wrong ELF wrapper will not load.


## Appendix E. Coverage and caveats

- **Public Turing table:** 163 opcode names from NVIDIA CUDA Binary Utilities, “Turing Instruction Set” (Table 6 in CUDA 12.8 documentation).

- **SM75 Rosetta inventory:** 160 base opcode names, 898 classes, 94 special-register names extracted from the `nvdisasm` 12.4 embedded ISA description.

- **Union covered here:** 184 instruction names (the 163 public names plus 21 additional Rosetta names).

- **Not covered by the public table:** 21 names (`AL2P`, `ALD`, `AST`, `CSMTEST`, `F2FP`, `FOOTPRINT`, `IDE`, `IPA`, `ISBERD`, `ISBEWR`, `LDTRAM`, `NANOTRAP`, `OUT`, `PIXLD`, `SCATTER`, `TTUCCTL`, `TTUGO`, `TTULD`, `TTUMACROFUSE`, `TTUOPEN`, `TTUST`). Some are graphics/ray-tracing or internal instructions; hardware availability and driver exposure vary by Turing SKU. They are documented here so the enumeration is complete, not because CUDA compute kernels should use them.

- **Public names absent as separate Rosetta SM75 base opcodes:** 24 names are treated as aliases/immediate-form compatibility spellings (see the `SM75 status` notes and the alias table in the source data); on SM75, `nvdisasm` usually expresses them through `IADD3`, `IMAD`, `LOP3`, `SHF`, `MOV`, `PLOP3`, `USHF`, `ULOP3`, `UPLOP3`, etc.

- **Official semantics gaps:** NVIDIA’s public table gives one-line descriptions, not full operand semantics. The “Use” notes above are a practical synthesis from the instruction names, the Rosetta form/property data, and known SASS behavior. For unusual graphics/ray instructions, treat the description as a locating hint and consult the exact form/encoding and hardware documentation.

- **No NVIDIA source code or Rosetta payload is included in this repository.** The extracted Rosetta data was used only as an offline reference to enumerate names, forms and fields.
