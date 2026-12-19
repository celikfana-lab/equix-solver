#!/usr/bin/env python3
"""CPU-only correctness gate for the GPU solver's algorithm.

It builds the Tor reference shim and tests/cpu_mirror.cpp, which compiles the
exact CUDA solver core as ordinary C++ and runs it with a simulated 96-thread
block.  The mirror checks HashX outputs against Tor's C HashX, verifies every
found solution with Tor's equix_verify, and checks the kernel's BLAKE2b effort
value against Python's hashlib.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from equix_solver.reference import ReferenceSolver, build_reference  # noqa: E402
from equix_solver.tor import (  # noqa: E402
    CHALLENGE_LEN,
    build_challenge,
    build_prefix,
    effort_ok,
    increment_nonce,
    pack_solution,
)


def check_reference() -> None:
    ref = ReferenceSolver()
    # From tevador/equix's own test suite.
    sols = ref.solve(b"01234567890123456789")
    assert len(sols) == 5, sols
    assert sols[0] == (0x4803, 0x6775, 0xC5C9, 0xD1B0, 0x1BC3, 0xE4F6, 0x4027, 0xF5AD)
    assert sols[1] == (0x5A8A, 0x9542, 0xEF99, 0xF0B9, 0x4905, 0x4E29, 0x2DA5, 0xFBD5)
    for sol in sols:
        assert ref.verify(b"01234567890123456789", sol) == 0
    # The b"a" vector from Tor's wrapper tests.
    sols = ref.solve(b"a")
    assert (0x2227, 0xA173, 0x365A, 0xB47D, 0x1BB2, 0xA077, 0x0D5E, 0xF25F) in sols
    keys, prog = ref.export(b"a")
    assert len(keys) == 4 and len(prog) == 512
    assert ref.hashx(b"a", 0) == ref.hashx(b"a", 0)
    ref.close()
    print("reference vectors: ok")


def check_tor_encoding() -> None:
    prefix = build_prefix(bytes(range(32)), bytes(range(32, 64)))
    nonce = bytes.fromhex("00112233445566778899aabbccddeeff")
    ch = build_challenge(prefix, nonce, 100)
    assert len(prefix) == 80 and len(ch) == CHALLENGE_LEN == 100
    assert ch[:16] == b"Tor hs intro v1\x00"
    assert ch[80:96] == nonce and ch[96:] == (100).to_bytes(4, "big")
    assert increment_nonce(b"\xff" * 16) == b"\x00" * 16
    assert increment_nonce(bytes(16)) == b"\x01" + bytes(15)
    # A valid EquiX solution for an unrelated challenge is not automatically
    # a valid Tor PoW; effort_ok is exactly Tor's BLAKE2b condition.
    sol = pack_solution([0] * 8)
    r = int.from_bytes(hashlib.blake2b(ch + sol, digest_size=4).digest(), "big")
    assert effort_ok(ch, sol, 1) == (r <= 0xFFFFFFFF)
    print("Tor challenge encoding: ok")


def check_mirror() -> None:
    lib = build_reference()
    exe = Path(tempfile.gettempdir()) / "equix_cpu_mirror"
    cmd = [
        os.environ.get("CXX", "g++"),
        "-O2",
        "-std=c++17",
        "-pthread",
        f"-I{ROOT / 'third_party/tor_equix/include'}",
        f"-I{ROOT / 'third_party/tor_equix/hashx/include'}",
        f"-I{ROOT / 'third_party/tor_equix/hashx/src'}",
        "-o",
        str(exe),
        str(ROOT / "tests/cpu_mirror.cpp"),
        f"-L{ROOT}",
        "-lequix_ref",
        f"-Wl,-rpath,{ROOT}",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

    prefix = build_prefix(bytes(range(32)), bytes(range(32, 64)))
    nonce = bytes.fromhex("00112233445566778899aabbccddeeff")
    tor_ch = build_challenge(prefix, nonce, 1)
    for challenge, expect_count in [
        (b"01234567890123456789", 5),
        (b"a", 3),
        (tor_ch, None),
    ]:
        r = subprocess.run(
            [str(exe), challenge.hex()],
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert r.returncode == 0, r.stderr + r.stdout
        m = re.search(r"count=(\d+) cpu_count=(\d+)", r.stdout)
        assert m, r.stdout
        count = int(m.group(1))
        if expect_count is not None:
            assert count == expect_count, r.stdout
        for line in r.stdout.splitlines():
            if not line.startswith("solo="):
                continue
            idx = tuple(int(x, 16) for x in line[5:].split())
            assert ReferenceSolver().verify(challenge, idx) == 0
        # Check the kernel's BLAKE2b output against hashlib.
        sols = [
            [int(x, 16) for x in line[5:].split()]
            for line in r.stdout.splitlines()
            if line.startswith("solo=")
        ]
        if sols and len(challenge) == 100:
            packed = pack_solution(sols[0])
            mr = re.search(r"r1=(\d+) r2=(\d+)", r.stdout)
            assert mr, r.stdout
            for label, eff, got in zip(
                ("r1", "r2"), (1, 0xDEADBEEF), map(int, mr.groups())
            ):
                msg = challenge[:80] + challenge[80:96] + eff.to_bytes(4, "big") + packed
                want = int.from_bytes(
                    hashlib.blake2b(msg, digest_size=4).digest(), "big"
                )
                assert got == want, (label, got, want)
        print(f"mirror challenge {challenge[:8]!r}: {count} valid solution(s): ok")


def check_specialized_mirror() -> None:
    """Run the generated program-specialized source through the CPU mirror."""

    from equix_solver.jit import generate_specialized_source

    lib = build_reference()
    ref = ReferenceSolver()
    keys, prog = ref.export(b"01234567890123456789")
    spec_cu = Path(tempfile.gettempdir()) / "equix_specialized_test.cu"
    spec_cu.write_text(generate_specialized_source(prog))
    spec_cpp = Path(tempfile.gettempdir()) / "equix_spec_mirror.cpp"
    source = (ROOT / "tests/cpu_mirror.cpp").read_text()
    original = '#include "../cuda/equix_kernel.cu"'
    assert original in source
    spec_cpp.write_text(source.replace(original, f'#include "{spec_cu}"'))
    exe = Path(tempfile.gettempdir()) / "equix_spec_mirror"
    r = subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-O2",
            "-std=c++17",
            "-pthread",
            f"-I{ROOT / 'third_party/tor_equix/include'}",
            f"-I{ROOT / 'third_party/tor_equix/hashx/include'}",
            f"-I{ROOT / 'third_party/tor_equix/hashx/src'}",
            "-o",
            str(exe),
            str(spec_cpp),
            f"-L{ROOT}",
            "-lequix_ref",
            f"-Wl,-rpath,{ROOT}",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    r = subprocess.run(
        [str(exe), b"01234567890123456789".hex()],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert r.returncode == 0, r.stderr + r.stdout
    m = re.search(r"count=(\d+) cpu_count=(\d+)", r.stdout)
    assert m and int(m.group(1)) == 5 == int(m.group(2)), r.stdout
    assert "4803 6775 c5c9 d1b0 1bc3 e4f6 4027 f5ad" in r.stdout
    print("program-specialized generated HashX: ok")


def main() -> int:
    check_reference()
    check_tor_encoding()
    check_mirror()
    check_specialized_mirror()
    print("ALL CPU TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
