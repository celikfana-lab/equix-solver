#!/usr/bin/env python3
"""Compile cuda/equix_kernel.cu to PTX (and optionally a CUBIN) with NVRTC."""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC = ROOT / "cuda" / "equix_kernel.cu"


def _candidates(name: str):
    env = os.environ.get("EQUIX_" + name.upper())
    if env:
        yield env
    # NVIDIA's pip wheels install namespace packages under nvidia/.
    for base in (Path.home() / ".local/lib", Path("/usr/local/lib")):
        yield from base.glob(f"python*/site-packages/nvidia/{name.lower()}/**/*")
    yield from Path("/usr/local/cuda/lib64").glob(f"*{name.lower()}*")
    yield from Path("/usr/local/cuda/bin").glob(name.lower())


def find_nvrtc() -> str:
    env = os.environ.get("EQUIX_NVRTC")
    if env and Path(env).exists():
        return env
    try:
        import nvidia  # type: ignore

        for p in nvidia.__path__:
            for sub in ("cuda_nvrtc", "cuda_nvrtc_cu12"):
                libdir = Path(p) / sub / "lib"
                for candidate in ("libnvrtc.so.12", "libnvrtc.so"):
                    f = libdir / candidate
                    if f.exists():
                        return str(f)
    except Exception:
        pass
    for directory in ("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"):
        for candidate in ("libnvrtc.so.12", "libnvrtc.so"):
            f = Path(directory) / candidate
            if f.exists():
                return str(f)
    raise FileNotFoundError(
        "libnvrtc not found; set EQUIX_NVRTC or install the CUDA toolkit"
    )


def find_ptxas() -> str:
    env = os.environ.get("EQUIX_PTXAS")
    if env:
        return env
    wheel_guess = (
        Path.home()
        / ".local/lib/python3.13/site-packages/nvidia/cuda_nvcc/bin/ptxas"
    )
    if wheel_guess.exists():
        return str(wheel_guess)
    try:
        import nvidia  # type: ignore

        for base in nvidia.__path__:
            f = Path(base) / "cuda_nvcc" / "bin" / "ptxas"
            if f.exists():
                return str(f)
    except Exception:
        pass
    from shutil import which

    found = which("ptxas")
    if found:
        return found
    raise FileNotFoundError("ptxas not found; set EQUIX_PTXAS")


def nvrtc_compile_to_ptx(source: str, arch: str = "compute_75") -> str:
    libpath = find_nvrtc()
    # NVRTC loads its builtins from the directory holding the shared library.
    libdir = str(Path(libpath).parent)
    old_ld = os.environ.get("LD_LIBRARY_PATH")
    os.environ["LD_LIBRARY_PATH"] = libdir + (
        ":" + old_ld if old_ld else ""
    )
    lib = ctypes.CDLL(libpath)
    lib.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.nvrtcCreateProgram.restype = ctypes.c_int
    lib.nvrtcCompileProgram.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    lib.nvrtcCompileProgram.restype = ctypes.c_int
    lib.nvrtcGetProgramLogSize.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(
        ctypes.byref(prog), source.encode(), b"equix_kernel.cu", 0, None, None
    )
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")
    try:
        opts = [
            f"--gpu-architecture={arch}".encode(),
            b"--std=c++17",
        ]
        arr = (ctypes.c_char_p * len(opts))(*opts)
        rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
        log_size = ctypes.c_size_t(0)
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
        log = ctypes.create_string_buffer(max(log_size.value, 1))
        lib.nvrtcGetProgramLog(prog, log)
        if rc != 0:
            raise RuntimeError(
                "NVRTC compile failed:\n"
                + log.value.decode(errors="replace")
            )
        size = ctypes.c_size_t(0)
        rc = lib.nvrtcGetPTXSize(prog, ctypes.byref(size))
        if rc != 0:
            raise RuntimeError(f"nvrtcGetPTXSize failed: {rc}")
        ptx = ctypes.create_string_buffer(size.value)
        rc = lib.nvrtcGetPTX(prog, ptx)
        if rc != 0:
            raise RuntimeError(f"nvrtcGetPTX failed: {rc}")
        return ptx.raw.decode(errors="replace")
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))


def compile_kernel(
    src: Path = DEFAULT_SRC,
    arch: str = "sm_75",
    ptx_out: Path | None = None,
    cubin_out: Path | None = None,
) -> tuple[Path | None, Path | None]:
    source = src.read_text()
    ptx = nvrtc_compile_to_ptx(source, "compute_" + arch.replace("sm_", ""))
    if ptx_out is None and cubin_out is None:
        ptx_out = ROOT / "equix_solver" / "equix_kernel.ptx"
    if ptx_out is not None:
        ptx_out.parent.mkdir(parents=True, exist_ok=True)
        ptx_out.write_text(ptx)
    if cubin_out is not None:
        ptxas = find_ptxas()
        cubin_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = cubin_out.with_suffix(".tmp.ptx")
        tmp.write_text(ptx)
        r = subprocess.run(
            [ptxas, "-arch=" + arch, "-O3", str(tmp), "-o", str(cubin_out)],
            capture_output=True,
            text=True,
        )
        tmp.unlink(missing_ok=True)
        if r.returncode != 0:
            raise RuntimeError("ptxas failed:\n" + r.stderr)
    return ptx_out, cubin_out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--arch", default="sm_75")
    ap.add_argument("--ptx", default=None)
    ap.add_argument("--cubin", default=None)
    args = ap.parse_args(argv)
    ptx_out = Path(args.ptx) if args.ptx else None
    cubin_out = Path(args.cubin) if args.cubin else None
    p, c = compile_kernel(Path(args.src), args.arch, ptx_out, cubin_out)
    if p:
        print(f"wrote {p} ({p.stat().st_size} bytes)")
    if c:
        print(f"wrote {c} ({c.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
