#!/usr/bin/env python3
"""GPU smoke test for the target T4.  Run this after cloning on Colab."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from equix_solver import EquixSolver  # noqa: E402
from equix_solver.reference import ReferenceSolver  # noqa: E402
from equix_solver.tor import (  # noqa: E402
    build_challenge,
    build_prefix,
    effort_ok,
    pack_solution,
)


def main() -> int:
    ref = ReferenceSolver()
    solver = EquixSolver(verbose=True)
    print("device:", solver.info)

    # 1. Standalone EquiX vector.  The DAG order is not bit-identical between
    # the CPU bucket insertion order and GPU atomics, so verify every returned
    # solution rather than requiring the same set ordering.
    challenge = b"01234567890123456789"
    sols = solver.solve_challenge(challenge)
    assert sols, "no solutions from the generic kernel"
    for sol in sols:
        assert ref.verify(challenge, sol) == 0, sol
    print(f"generic fixed challenge: {len(sols)} valid solution(s)")

    # 2. The same challenge through the NVRTC program-specialized kernel.
    spec_sols = solver.solve_challenge(challenge, specialized=True)
    assert spec_sols, "no solutions from the specialized kernel"
    for sol in spec_sols:
        assert ref.verify(challenge, sol) == 0, sol
    print(
        f"program-specialized challenge: {len(spec_sols)} valid solution(s), "
        f"NVRTC compile {solver.spec_compile_ms:.0f} ms"
    )

    # 3. Tor hs_pow_solve loop on a real 100-byte challenge.
    blinded_id = bytes(range(1, 33))
    seed = bytes(range(32, 64))
    prefix = build_prefix(blinded_id, seed)
    hit = solver.solve_tor(
        prefix, effort=1, nonce=bytes(16), time_limit=120.0
    )
    assert hit is not None, "Tor solver timed out at effort 1"
    tor_challenge = build_challenge(prefix, hit["nonce"], 1)
    assert ref.verify(tor_challenge, hit["idx"]) == 0
    assert effort_ok(tor_challenge, pack_solution(hit["idx"]), 1)
    print(
        f"Tor hit: nonce={hit['nonce'].hex()} solution={hit['equix_solution'].hex()} "
        f"attempts={hit['attempts']} kernel={hit['kernel_ms']:.3f} ms "
        f"total={hit['elapsed_s']:.3f} s"
    )

    # 4. Kernel-only throughput with all 65536 hashes per job included.
    bench = solver.benchmark_fixed(tor_challenge, jobs=1024, repeats=3)
    print(
        f"generic: {bench['nonces_per_s']:.1f} jobs/s, "
        f"{bench['hashes_per_s'] / 1e6:.2f} MH/s hash-equivalent "
        f"(best {bench['best_ms']:.3f} ms for {bench['jobs']} jobs)"
    )
    bench_spec = solver.benchmark_fixed(
        tor_challenge, jobs=1024, repeats=3, specialized=True
    )
    print(
        f"specialized: {bench_spec['nonces_per_s']:.1f} jobs/s, "
        f"{bench_spec['hashes_per_s'] / 1e6:.2f} MH/s, "
        f"NVRTC {bench_spec['compile_ms']:.0f} ms"
    )
    print("ALL GPU TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
