"""Command line front end: python -m equix_solver <command>."""

from __future__ import annotations

import argparse
import json
import sys
import time

from .reference import ReferenceSolver
from .tor import (
    PSTRING,
    build_challenge,
    build_prefix,
    effort_ok,
    effort_value,
    pack_solution,
)


def _hexbytes(value: str, n: int, what: str) -> bytes:
    try:
        raw = bytes.fromhex(value)
    except ValueError as exc:
        raise SystemExit(f"{what} is not valid hex: {exc}")
    if len(raw) != n:
        raise SystemExit(f"{what} must be {n} bytes, got {len(raw)}")
    return raw


def cmd_solve(args) -> int:
    if args.challenge is not None:
        challenge = _hexbytes(args.challenge, 100, "--challenge")
    elif args.text is not None:
        challenge = args.text.encode()
    else:
        raise SystemExit("give --challenge HEX (Tor 100-byte challenge) or --text")
    ref = ReferenceSolver()
    if args.cpu:
        sols = ref.solve(challenge)
        for sol in sols:
            print(" ".join(f"{x:04x}" for x in sol))
        print(f"{len(sols)} solution(s) (CPU)", file=sys.stderr)
        return 0
    from .cuda import EquixSolver

    solver = EquixSolver(device=args.device, verbose=args.verbose)
    sols = solver.solve_challenge(challenge, specialized=args.specialized)
    for sol in sols:
        print(" ".join(f"{x:04x}" for x in sol))
    print(f"{len(sols)} solution(s) (GPU: {solver.info})", file=sys.stderr)
    for sol in sols:
        assert ref.verify(challenge, sol) == 0
    return 0


def cmd_verify(args) -> int:
    challenge = _hexbytes(args.challenge, 100, "--challenge")
    if args.solution_hex:
        raw = _hexbytes(args.solution_hex, 16, "--solution")
        idx = tuple(
            int.from_bytes(raw[i : i + 2], "little") for i in range(0, 16, 2)
        )
    elif args.idx:
        if len(args.idx) != 8:
            raise SystemExit("--idx needs exactly 8 decimal or 0x-prefixed values")
        idx = tuple(int(x, 0) for x in args.idx)
    else:
        raise SystemExit("give --solution HEX or --idx I0 ... I7")
    ref = ReferenceSolver()
    result = ref.verify(challenge, idx)
    names = [
        "OK",
        "FAIL_CHALLENGE",
        "FAIL_ORDER",
        "FAIL_PARTIAL_SUM",
        "FAIL_FINAL_SUM",
        "FAIL_COMPILE",
        "FAIL_NO_SOLVER",
        "FAIL_INTERNAL",
    ]
    packed = pack_solution(idx)
    r = effort_value(challenge, packed)
    print(
        json.dumps(
            {
                "equix_result": result,
                "equix_result_name": names[result] if 0 <= result < len(names) else "?",
                "effort_r": r,
                "effort_ok_for_effort_1": effort_ok(challenge, packed, 1),
            },
            indent=2,
        )
    )
    return 0 if result == 0 else 1


def cmd_tor(args) -> int:
    blinded_id = _hexbytes(args.blinded_id, 32, "--blinded-id")
    seed = _hexbytes(args.seed, 32, "--seed")
    prefix = build_prefix(blinded_id, seed)
    nonce = (
        _hexbytes(args.nonce, 16, "--nonce")
        if args.nonce
        else __import__("os").urandom(16)
    )
    from .cuda import EquixSolver

    solver = EquixSolver(device=args.device, verbose=args.verbose)
    started = time.perf_counter()
    result = solver.solve_tor(
        prefix,
        args.effort,
        nonce=nonce,
        initial_chunk=args.initial_chunk,
        max_chunk=args.max_chunk,
        max_attempts=args.max_attempts,
        time_limit=args.time_limit,
    )
    elapsed = time.perf_counter() - started
    if result is None:
        print("no solution within the limits", file=sys.stderr)
        return 1
    challenge = build_challenge(prefix, result["nonce"], args.effort)
    result.update(
        {
            "challenge": challenge.hex(),
            "solution": result["equix_solution"].hex(),
            "idx_hex": " ".join(f"{x:04x}" for x in result["idx"]),
            "nonce_hex": result["nonce"].hex(),
            "blinded_id": blinded_id.hex(),
            "seed": seed.hex(),
            "prefix": prefix.hex(),
            "effort_r": effort_value(challenge, result["equix_solution"]),
            "verified": effort_ok(challenge, result["equix_solution"], args.effort),
            "total_s": elapsed,
        }
    )
    result.pop("equix_solution", None)
    result.pop("nonce", None)
    result.pop("seed_head", None)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"device:   {solver.info}")
        print(f"nonce:    {result['nonce_hex']}")
        print(f"solution: {result['solution']}")
        print(f"idx:      {result['idx_hex']}")
        print(f"effort:   {result['effort']}  R={result['effort_r']}  verified={result['verified']}")
        print(f"attempts: {result['attempts']} nonces in {result['chunks']} chunk(s), "
              f"kernel={result['kernel_ms']:.3f} ms, total={elapsed:.3f} s")
    return 0


def cmd_bench(args) -> int:
    from .cuda import EquixSolver

    if args.challenge:
        challenge = _hexbytes(args.challenge, 100, "--challenge")
    else:
        seed = bytes(range(32))
        nonce = (0).to_bytes(16, "little")
        challenge = build_challenge(
            build_prefix(bytes(range(32)), seed), nonce, 1
        )
    solver = EquixSolver(device=args.device, verbose=args.verbose)
    print(f"device: {solver.info}", file=sys.stderr)
    result = solver.benchmark_fixed(
        challenge,
        jobs=args.jobs,
        repeats=args.repeats,
        specialized=args.specialized,
    )
    print(json.dumps(result, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m equix_solver",
        description="Equi-X GPU solver compatible with Tor's hidden-service PoW",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("solve", help="solve an Equi-X challenge (CPU or GPU)")
    p.add_argument("--challenge", help="100-byte Tor challenge as hex")
    p.add_argument("--text", help="arbitrary challenge text (standalone Equi-X)")
    p.add_argument("--cpu", action="store_true", help="use the CPU reference")
    p.add_argument(
        "--specialized",
        action="store_true",
        help="unroll this challenge's HashX program with NVRTC (fixed-challenge JIT)",
    )
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("verify", help="verify a solution with the CPU reference")
    p.add_argument("--challenge", required=True, help="100-byte Tor challenge as hex")
    p.add_argument("--solution", dest="solution_hex", help="16-byte packed solution")
    p.add_argument(
        "--idx", nargs=8, metavar="IDX", help="eight 16-bit indices (decimal or 0x)"
    )
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("tor", help="run Tor's hs_pow_solve loop on the GPU")
    p.add_argument("--blinded-id", required=True, help="32-byte service blinded id")
    p.add_argument("--seed", required=True, help="32-byte PoW seed C")
    p.add_argument("--effort", type=int, default=1)
    p.add_argument("--nonce", help="optional 16-byte starting nonce (random default)")
    p.add_argument("--initial-chunk", type=int, default=64)
    p.add_argument("--max-chunk", type=int, default=4096)
    p.add_argument("--max-attempts", type=int, default=None)
    p.add_argument("--time-limit", type=float, default=None)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--json", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_tor)

    p = sub.add_parser("bench", help="kernel-only fixed-challenge throughput")
    p.add_argument("--challenge", help="optional 100-byte Tor challenge")
    p.add_argument("--jobs", type=int, default=1024)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--specialized",
        action="store_true",
        help="also benchmark the NVRTC program-specialized kernel",
    )
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_bench)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
