# equix-solver

A CUDA solver for **Equi-X**, the Equihash(60,3)-style proof of work used by
Tor's onion-service DoS defense (`hs_pow.c`). The host, CLI, reference code
and JIT are C/C++; there is **no Python** in the repository.

Tor's encoding is implemented exactly:

```
challenge = "Tor hs intro v1\0" || blinded_id || seed || nonce || uint32_be(effort)
solution  = 8 x uint16 indices (16 bytes)
BLAKE2b-256-4(challenge || solution) -> R
accept iff R * effort <= UINT32_MAX
```

The result fields match Tor's `hs_pow_solution_t`: nonce, effort, seed head
(first four seed bytes), and the 16-byte Equi-X solution.

## JIT pipeline (C -> PTX -> driver JIT)

There is no Python generator and no NVRTC in the JIT path. For a fixed
challenge:

1. `src/hashx_jit.c` emits a complete PTX module containing
   `equix_hashx_jit`, with the 512-instruction HashX program unrolled into
   real 64-bit registers and compile-time branch labels.
2. `src/cuda_driver.cpp` calls `cuModuleLoadData()` on that PTX; the **CUDA
   driver** JIT-compiles it for the T4.
3. The kernel computes all 65,536 HashX values into a device buffer.
4. The checked-in precompiled `equix_from_hashes_kernel` performs Tor's
   bucket joins and emits the Equi-X solutions.

The generated PTX is `.version 7.5` / `.target sm_75`, matching the T4.
This is the same architecture as anubis-solver's C PTX JIT: C emits PTX, the
driver consumes PTX.

## Direct SASS path (C -> SM75 SASS -> CUBIN)

The fixed-challenge solver also has a path that bypasses PTX and ptxas
entirely. `src/sass_jit.c` emits SM75 SASS instructions directly and wraps
them in a minimal CUDA ELF cubin:

1. `src/sass_jit.c` lowers the 512-instruction HashX program, SipHash
   expansion/finalisation and the Equi-X hash store to the Turing subset
   `MOV`, `IMAD`, `IMAD.WIDE.U32`, `IADD3`, `IADD3.X`, `LOP3.LUT`, `SHF`,
   `ISETP`, `PLOP3`, `S2R`, `STG`, `BRA`, `BSSY`/`BSYNC`, `EXIT` and `NOP`.
2. It writes 128-bit instruction words plus the `.nv.info`,
   `.nv.info.equix_hashx_jit`, `.nv.constant0.equix_hashx_jit`, `.text`
   and symbol-table metadata needed by `cuModuleLoadData()`.
3. The kernel uses 64 registers, no stack and no shared memory. Every
   instruction carries an explicit stall count, and the two `S2R`
   instructions use scoreboard 0, matching ptxas's own prologue schedule.

The result is a cubin; **no PTX is generated and no driver JIT runs at solve
time.** The checked-in emitter was validated offline with `nvdisasm` and
`cuobjdump`, and an independent CPU interpreter of the emitted instruction
stream reproduced Tor's HashX output for all 65,536 inputs across several
seeds before the first GPU run.

See [docs/TURING_SASS_ISA.md](docs/TURING_SASS_ISA.md) for the complete
SM75/Turing SASS reference: the 184 public/recognized instruction names,
all 898 SM75 instruction classes/forms, 94 special registers, encoding and
scoreboard rules, and hand-written-SASS examples.

See [docs/SASS_SCHEDULER.md](docs/SASS_SCHEDULER.md) for the direct-SASS
scheduler model, fixed latencies, WAW ordering, `IADD3.X` carry-predicate
semantics, diagnostic environment variables, and the T4 validation procedure.

Use it with:

```bash
./bin/equix-solver solve --text 01234567890123456789 --sass
./bin/equix-solver bench --jobs 1024 --repeats 3 --sass
./bin/equix-solver stream --count 200 --prefetch 2 --sass
./bin/equix-solver stream --count 13 --prefetch 2 --sass --debug-hashes
```

`stream --sass --debug-hashes` compares every generated HashX table against
Tor's CPU HashX before the reducer runs, so it is the quickest first check on
a new GPU/driver.

### Why Tor mode does not JIT per nonce

In Tor's PoW the nonce is inside the Equi-X challenge, so every nonce is a new
HashX seed and a new 512-instruction HashX program. Recompiling a specialized
kernel per nonce would take seconds to solve a microsecond problem.

`tor` therefore builds a batch of HashX programs on the CPU and runs the
generic interpreter kernel (`equix_tor_kernel`, checked in as CUBIN/PTX). That
kernel also computes Tor's BLAKE2b effort test on the GPU and uses a global
stop flag so a hit does not wait for the rest of the batch.

The fixed-challenge path (`solve`, `bench`) uses the C-emitted PTX JIT.

## Quick start on Colab T4

```bash
git clone https://github.com/celikfana-lab/equix-solver.git
cd equix-solver
make -j4
make test                       # CPU-only correctness gate

# Tor hs_pow_solve loop with a deterministic example ID/seed.
./bin/equix-solver tor \
  --blinded-id 0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20 \
  --seed 202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f \
  --effort 1 --json

# Fixed-challenge JIT + reducer, kernel-only throughput.
./bin/equix-solver bench --jobs 1024 --repeats 3
```

`colab_t4.sh` is a one-shot version of the build, CPU test, Tor solve and
bench sequence.

## CLI

```text
equix-solver solve --text STRING | --challenge HEX [--cpu|--interpret|--sass] [--device N]
equix-solver verify --challenge HEX --solution HEX
equix-solver tor --blinded-id HEX --seed HEX --effort N [--nonce HEX] [--json]
equix-solver stream [--count N] [--prefetch N] [--sass]
equix-solver bench [--challenge HEX] [--jobs N] [--repeats N] [--sass]
```

* `solve` without a mode flag uses the C-emitted HashX PTX JIT and verifies
  every returned solution with Tor's `equix_verify`.
* `solve --interpret` uses the precompiled interpreter CUBIN: it uploads the
  512-instruction HashX program as input data and the CUBIN executes it. No
  PTX JIT and no compiler are involved.
* `solve --sass` uses the direct SM75 SASS emitter and loads the generated
  cubin with `cuModuleLoadData()`. No PTX is produced.
* `solve --cpu` is Tor's reference C solver (compiled HashX).
* `tor` starts from a random 16-byte nonce unless `--nonce` is supplied and
  increments it as a little-endian integer, exactly like Tor. It checks the
  solution on both GPU and CPU before returning it.
* `bench` reports the hash kernel's real hash rate (PTX JIT by default, direct
  SASS with `--sass`)
  (`hash_kernel_hashes_per_s`), the reducer's jobs/s, and the reducer's
  hash-equivalent rate. The hash kernel is run once for the fixed challenge,
  then the reducer reuses that hash table for all jobs, so the two rates
  measure different stages.
* `stream --count 200` solves 200 distinct consecutive nonces with a live
  producer/consumer pipeline. The producer thread builds the next challenge's
  HashX program, emits its PTX or direct SASS cubin and loads it while the
  consumer thread runs the previous challenge on the GPU. A bounded
  `--prefetch` queue means nothing is pre-generated as a batch.
  Add `--debug-hashes` to compare the JIT hash table against Tor's CPU HashX
  before the reducer runs.

## How the kernels work

* One CUDA block owns a ~2.93 MB `Heap` and processes a grid-stride list of
  jobs.
* The reducer's stage 0 hashes/loads 65,536 values into 256 coarse buckets;
  three bucket-pair join stages follow Tor's `solver.c`.
* One warp owns one coarse bucket pair. Three matching warps per block each
  keep a 3.5 KB fine hash table in shared memory.
* Self-pair buckets (`b = 0, 128`) reproduce the CPU's insert-then-pair
  order.
* Solutions are built in the same tree order as `equix_verify`; capacity is
  eight solutions per challenge (`EQUIX_MAX_SOLS`).
* The generic HashX interpreter kernel handles Tor's per-nonce challenges.
  The C-emitted PTX kernel handles the fixed-challenge unrolled case.

## CPU tests without a GPU

`make test` builds and runs:

* `tests/test_ref.c` — Tor reference vectors, HashX export, Tor BLAKE2b-4
  vectors, a non-empty C PTX emitter check, and an ELF/CUBIN check for the
  direct SASS emitter.
* `tests/cpu_mirror.cpp` — includes the real `cuda/equix_kernel.cu` with a
  small CUDA compatibility layer and runs `solve_one` on 96 pthreads (three
  warps). It checks HashX against Tor's C HashX, verifies every solution with
  `equix_verify`, and checks the kernel's BLAKE2b against Tor's BLAKE2b.
* CLI checks for `solve --cpu` and `verify`.

The emitted PTX was additionally assembled with `ptxas -arch=sm_75` during
development: `equix_hashx_jit` uses 38 registers, 0 bytes of stack and 0
spills.

## Rebuilding the checked-in GPU kernels

The generic CUBIN/PTX under `kernels/` are checked in, so the target machine
needs neither nvcc nor NVRTC. If `cuda/equix_kernel.cu` is edited, rebuild
them on a machine with nvcc:

```bash
make kernels    # nvcc -arch=sm_75 -> kernels/equix_kernel{,_sm75.cubin}
```

If neither the CUBIN nor the PTX loads, `src/cuda_driver.cpp` has a C++
NVRTC fallback that compiles `cuda/equix_kernel.cu` for the actual device.

## Repository layout

```text
src/                  C/C++ host, CLI, CUDA driver wrapper, C PTX JIT emitter
docs/                 SM75/Turing SASS ISA reference and scheduler notes
cuda/equix_kernel.cu  generic Tor interpreter + reducer kernels
kernels/              checked-in PTX and sm_75 CUBIN for the generic kernels
native/               flat C ABI around Tor's reference EquiX/HashX
tests/                C/C++ CPU tests and shell test driver
third_party/tor_equix Tor's src/ext/equix + licenses
colab_t4.sh           build/test/solve/bench sequence for a T4
```

## Requirements

* NVIDIA driver with `libcuda.so.1` (T4 on Colab).
* `gcc`/`g++` and `make` to build; no Python.
* NVRTC is optional (only the generic-kernel fallback).
* `nvcc` is optional (only to rebuild the checked-in kernels).

## License

LGPL-3.0-or-later. The Equi-X/HashX reference in `third_party/tor_equix/` is
Copyright (c) 2020 tevador and comes from Tor's source tree; see
`THIRD_PARTY_NOTICES.md` and the license files there.
