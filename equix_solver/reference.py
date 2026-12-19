"""CPU oracle for Equi-X, built directly from Tor's reference C sources."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
TOR_EQUIX = ROOT / "third_party" / "tor_equix"
DEFAULT_LIB = ROOT / "libequix_ref.so"

# Every C file Tor uses for Equi-X + the interpreted HashX path.  compiler_x86
# is kept so the reference can use Tor's compiled HashX as well.
_SOURCES = [
    "native/equix_shim.c",
    "third_party/tor_equix/src/context.c",
    "third_party/tor_equix/src/equix.c",
    "third_party/tor_equix/src/solver.c",
    "third_party/tor_equix/hashx/src/blake2.c",
    "third_party/tor_equix/hashx/src/compiler.c",
    "third_party/tor_equix/hashx/src/compiler_x86.c",
    "third_party/tor_equix/hashx/src/context.c",
    "third_party/tor_equix/hashx/src/hashx.c",
    "third_party/tor_equix/hashx/src/program.c",
    "third_party/tor_equix/hashx/src/program_exec.c",
    "third_party/tor_equix/hashx/src/siphash.c",
    "third_party/tor_equix/hashx/src/siphash_rng.c",
    "third_party/tor_equix/hashx/src/virtual_memory.c",
]


def build_reference(force: bool = False, output: Path = DEFAULT_LIB) -> Path:
    """Compile libequix_ref.so from the vendored Tor sources."""

    if output.exists() and not force:
        return output
    cc = os.environ.get("CC", "gcc")
    cmd = [
        cc,
        "-O3",
        "-shared",
        "-fPIC",
        "-DHASHX_SIZE=8",
        f"-I{TOR_EQUIX / 'include'}",
        f"-I{TOR_EQUIX / 'hashx' / 'include'}",
        f"-I{TOR_EQUIX / 'hashx' / 'src'}",
        "-o",
        str(output),
    ] + [str(ROOT / s) for s in _SOURCES]
    result = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "building the Equi-X CPU reference failed:\n" + result.stderr
        )
    return output


_LIB: Optional[ctypes.CDLL] = None


def _load_library() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    path = build_reference()
    lib = ctypes.CDLL(str(path))
    lib.ex_ref_alloc.restype = ctypes.c_void_p
    lib.ex_ref_alloc.argtypes = []
    lib.ex_ref_free.restype = None
    lib.ex_ref_free.argtypes = [ctypes.c_void_p]
    lib.ex_ref_solve.restype = ctypes.c_int
    lib.ex_ref_solve.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint16 * 8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.ex_ref_verify.restype = ctypes.c_int
    lib.ex_ref_verify.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.ex_ref_export.restype = ctypes.c_int
    lib.ex_ref_export.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.ex_ref_hashx.restype = ctypes.c_int
    lib.ex_ref_hashx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    _LIB = lib
    return lib


class ReferenceSolver:
    """Pooled CPU reference context.

    ``solve`` returns a list of 8-tuples.  ``verify`` returns Tor's
    ``equix_result`` (0 == EQUIX_OK).  ``export`` returns (keys, packed
    program) for the GPU interpreter, or None when HashX rejects the seed.
    """

    def __init__(self) -> None:
        self._lib = _load_library()
        self._ctx = self._lib.ex_ref_alloc()
        if not self._ctx:
            raise MemoryError("ex_ref_alloc failed")

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.ex_ref_free(self._ctx)
            self._ctx = None

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass

    def solve(self, challenge: bytes) -> List[Tuple[int, ...]]:
        out = (ctypes.c_uint16 * 8 * 8)()
        count = ctypes.c_uint32(0)
        flags = ctypes.c_uint32(0)
        buf = ctypes.create_string_buffer(challenge, len(challenge))
        rc = self._lib.ex_ref_solve(
            self._ctx,
            buf,
            len(challenge),
            out,
            ctypes.byref(count),
            ctypes.byref(flags),
        )
        if rc != 0:
            if rc == 1:
                return []
            raise RuntimeError(f"equix_solve failed with result {rc}")
        return [tuple(int(out[i][j]) for j in range(8)) for i in range(count.value)]

    def verify(self, challenge: bytes, idx: Sequence[int]) -> int:
        if len(idx) != 8:
            raise ValueError("an Equi-X solution has exactly 8 indices")
        arr = (ctypes.c_uint16 * 8)(*[int(x) & 0xFFFF for x in idx])
        buf = ctypes.create_string_buffer(challenge, len(challenge))
        return int(
            self._lib.ex_ref_verify(self._ctx, buf, len(challenge), arr)
        )

    def export(self, challenge: bytes) -> Optional[Tuple[List[int], List[int]]]:
        keys = (ctypes.c_uint64 * 4)()
        prog = (ctypes.c_uint64 * 512)()
        count = ctypes.c_uint32(0)
        buf = ctypes.create_string_buffer(challenge, len(challenge))
        rc = self._lib.ex_ref_export(
            self._ctx,
            buf,
            len(challenge),
            keys,
            prog,
            ctypes.byref(count),
        )
        if rc == 1:
            return None
        if rc != 0:
            raise RuntimeError(f"hashx export failed with result {rc}")
        return [int(keys[i]) for i in range(4)], [int(prog[i]) for i in range(512)]

    def hashx(self, seed: bytes, index: int) -> bytes:
        out = ctypes.create_string_buffer(8)
        buf = ctypes.create_string_buffer(seed, len(seed))
        rc = self._lib.ex_ref_hashx(
            self._ctx, buf, len(seed), ctypes.c_uint64(index), out
        )
        if rc != 0:
            raise RuntimeError(f"hashx failed with result {rc}")
        return out.raw
