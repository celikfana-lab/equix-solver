"""CUDA driver-API backend for the Equi-X kernels.

The module talks to libcuda.so.1 through ctypes, so it needs no PyCUDA,
numba or torch.  A T4 image only needs a working NVIDIA driver and the
checked-in CUBIN/PTX; if neither loads, the CUDA source is compiled with
NVRTC at run time (the toolkit ships with Colab).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .reference import ReferenceSolver
from .tor import (
    CHALLENGE_LEN,
    NONCE_LEN,
    PREFIX_LEN,
    PSTRING_LEN,
    SOLUTION_LEN,
    build_challenge,
    effort_ok,
    increment_nonce,
    pack_solution,
)

ROOT = Path(__file__).resolve().parent.parent
PTX_PATH = ROOT / "equix_solver" / "equix_kernel.ptx"
CUBIN_PATH = ROOT / "equix_solver" / "equix_kernel_sm75.cubin"
SOURCE_PATH = ROOT / "cuda" / "equix_kernel.cu"

BLOCK_SIZE = 256
MATCH_WARPS = 3
HEAP_SIZE = 2_927_616
SMEM_TOTAL = 4096 + MATCH_WARPS * 3584 + 16 + 8 * 8 * 2
MAX_JOBS = 8192
RESULT_SIZE = 136
TOR_HIT_SIZE = 44

CUDA_SUCCESS = 0


class CudaUnavailable(RuntimeError):
    pass


def _find_nvrtc() -> str:
    env = os.environ.get("EQUIX_NVRTC")
    if env and Path(env).exists():
        return env
    try:
        import nvidia  # type: ignore

        for base in nvidia.__path__:
            for sub in ("cuda_nvrtc", "cuda_nvrtc_cu12"):
                for name in ("libnvrtc.so.12", "libnvrtc.so"):
                    f = Path(base) / sub / "lib" / name
                    if f.exists():
                        return str(f)
    except Exception:
        pass
    for d in ("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"):
        for name in ("libnvrtc.so.12", "libnvrtc.so"):
            f = Path(d) / name
            if f.exists():
                return str(f)
    found = ctypes.util.find_library("nvrtc")
    if found:
        return found
    raise CudaUnavailable(
        "libnvrtc was not found; set EQUIX_NVRTC or install the CUDA toolkit"
    )


def nvrtc_compile_to_ptx(source: str, major: int, minor: int) -> str:
    """Compile CUDA C to PTX for this GPU with NVRTC."""

    libpath = _find_nvrtc()
    libdir = str(Path(libpath).parent)
    old = os.environ.get("LD_LIBRARY_PATH")
    os.environ["LD_LIBRARY_PATH"] = libdir + (":" + old if old else "")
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
    lib.nvrtcGetPTXSize.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(
        ctypes.byref(prog), source.encode(), b"equix_kernel.cu", 0, None, None
    )
    if rc != CUDA_SUCCESS:
        raise CudaUnavailable(f"nvrtcCreateProgram failed ({rc})")
    try:
        opts = [
            f"--gpu-architecture=compute_{major}{minor}".encode(),
            b"--std=c++17",
        ]
        arr = (ctypes.c_char_p * len(opts))(*opts)
        rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
        log_size = ctypes.c_size_t(0)
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
        log = ctypes.create_string_buffer(max(log_size.value, 1))
        lib.nvrtcGetProgramLog(prog, log)
        if rc != CUDA_SUCCESS:
            raise CudaUnavailable(
                "NVRTC compile failed:\n" + log.value.decode(errors="replace")
            )
        size = ctypes.c_size_t(0)
        rc = lib.nvrtcGetPTXSize(prog, ctypes.byref(size))
        if rc != CUDA_SUCCESS:
            raise CudaUnavailable(f"nvrtcGetPTXSize failed ({rc})")
        ptx = ctypes.create_string_buffer(size.value)
        rc = lib.nvrtcGetPTX(prog, ptx)
        if rc != CUDA_SUCCESS:
            raise CudaUnavailable(f"nvrtcGetPTX failed ({rc})")
        return ptx.raw.decode(errors="replace")
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))


class _Driver:
    def __init__(self) -> None:
        names = [
            "libcuda.so.1",
            "libcuda.so",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/local/nvidia/lib64/libcuda.so.1",
        ]
        lib = None
        for name in names:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            raise CudaUnavailable(
                "libcuda.so.1 not found. On Colab this usually means the "
                "NVIDIA runtime was not attached to the notebook."
            )
        self.lib = lib
        L = lib
        L.cuInit.argtypes = [ctypes.c_uint]
        L.cuInit.restype = ctypes.c_int
        L.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        L.cuDeviceGetCount.restype = ctypes.c_int
        L.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.cuDeviceGet.restype = ctypes.c_int
        L.cuDeviceGetName.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        L.cuDeviceGetName.restype = ctypes.c_int
        L.cuDeviceComputeCapability.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        L.cuDeviceComputeCapability.restype = ctypes.c_int
        L.cuDeviceGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        L.cuDeviceGetAttribute.restype = ctypes.c_int
        L.cuDevicePrimaryCtxRetain.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
        ]
        L.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
        L.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        L.cuCtxSetCurrent.restype = ctypes.c_int
        L.cuCtxSynchronize.argtypes = []
        L.cuCtxSynchronize.restype = ctypes.c_int
        L.cuModuleLoadData.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        L.cuModuleLoadData.restype = ctypes.c_int
        L.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        L.cuModuleGetFunction.restype = ctypes.c_int
        L.cuModuleUnload.argtypes = [ctypes.c_void_p]
        L.cuModuleUnload.restype = ctypes.c_int
        L.cuMemAlloc_v2.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        L.cuMemAlloc_v2.restype = ctypes.c_int
        L.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        L.cuMemFree_v2.restype = ctypes.c_int
        L.cuMemcpyHtoD_v2.argtypes = [
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        L.cuMemcpyHtoD_v2.restype = ctypes.c_int
        L.cuMemcpyDtoH_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_size_t,
        ]
        L.cuMemcpyDtoH_v2.restype = ctypes.c_int
        L.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        L.cuMemsetD8_v2.restype = ctypes.c_int
        L.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        L.cuLaunchKernel.restype = ctypes.c_int
        L.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        L.cuEventCreate.restype = ctypes.c_int
        L.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.cuEventRecord.restype = ctypes.c_int
        L.cuEventSynchronize.argtypes = [ctypes.c_void_p]
        L.cuEventSynchronize.restype = ctypes.c_int
        L.cuEventElapsedTime.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        L.cuEventElapsedTime.restype = ctypes.c_int
        L.cuEventDestroy_v2.argtypes = [ctypes.c_void_p]
        L.cuEventDestroy_v2.restype = ctypes.c_int

    def check(self, rc: int, what: str) -> None:
        if rc != CUDA_SUCCESS:
            raise CudaUnavailable(f"{what} failed with CUresult {rc}")


class EquixSolver:
    """GPU Equi-X solver.

    ``solve_challenge`` / ``solve_challenges`` run the generic kernel.
    ``solve_tor`` reproduces Tor's hs_pow_solve loop: it starts from a random
    nonce, increments it as a 16-byte little-endian integer, and stops on the
    first solution that passes BLAKE2b(C || S) with R * effort <= 2^32-1.
    """

    def __init__(
        self,
        device: int = 0,
        blocks: Optional[int] = None,
        block_size: int = BLOCK_SIZE,
        verbose: bool = False,
    ) -> None:
        self.driver = _Driver()
        L = self.driver.lib
        self.driver.check(L.cuInit(0), "cuInit")
        count = ctypes.c_int(0)
        self.driver.check(L.cuDeviceGetCount(ctypes.byref(count)), "cuDeviceGetCount")
        if count.value <= 0:
            raise CudaUnavailable("no CUDA device is visible")
        if not 0 <= device < count.value:
            raise ValueError(f"device must be in [0, {count.value})")
        self.device = ctypes.c_int(0)
        self.driver.check(
            L.cuDeviceGet(ctypes.byref(self.device), device), "cuDeviceGet"
        )
        self.context = ctypes.c_void_p()
        self.driver.check(
            L.cuDevicePrimaryCtxRetain(
                ctypes.byref(self.context), self.device.value
            ),
            "cuDevicePrimaryCtxRetain",
        )
        self.driver.check(
            L.cuCtxSetCurrent(self.context), "cuCtxSetCurrent"
        )
        raw_name = ctypes.create_string_buffer(256)
        L.cuDeviceGetName(raw_name, 255, self.device.value)
        self.name = raw_name.value.decode(errors="replace")
        self.major = ctypes.c_int(0)
        self.minor = ctypes.c_int(0)
        L.cuDeviceComputeCapability(
            ctypes.byref(self.major), ctypes.byref(self.minor), self.device.value
        )
        self.compute_capability = (self.major.value, self.minor.value)
        self.sm_count = ctypes.c_int(0)
        L.cuDeviceGetAttribute(
            ctypes.byref(self.sm_count), 16, self.device.value
        )
        self.block_size = int(block_size)
        self.blocks = int(blocks or max(1, self.sm_count.value * 4))
        self.blocks = min(self.blocks, 1024)

        self.module, self.load_kind = self._load_module()
        self.fn_solve = ctypes.c_void_p()
        self.fn_tor = ctypes.c_void_p()
        self.driver.check(
            L.cuModuleGetFunction(
                ctypes.byref(self.fn_solve),
                self.module,
                b"equix_solve_kernel",
            ),
            "cuModuleGetFunction(equix_solve_kernel)",
        )
        self.driver.check(
            L.cuModuleGetFunction(
                ctypes.byref(self.fn_tor), self.module, b"equix_tor_kernel"
            ),
            "cuModuleGetFunction(equix_tor_kernel)",
        )

        # Persistent device buffers.
        self.d_work = self._alloc(self.blocks * HEAP_SIZE, "work heaps")
        self.d_prog = self._alloc(MAX_JOBS * 512 * 8, "HashX programs")
        self.d_keys = self._alloc(MAX_JOBS * 4 * 8, "HashX keys")
        self.d_nonces = self._alloc(MAX_JOBS * NONCE_LEN, "nonces")
        self.d_prefix = self._alloc(PREFIX_LEN, "Tor prefix")
        self.d_results = self._alloc(MAX_JOBS * RESULT_SIZE, "results")
        self.d_hit = self._alloc(TOR_HIT_SIZE, "Tor hit")
        self.d_stop = self._alloc(4, "stop flag")

        self.ev_start = ctypes.c_void_p()
        self.ev_stop = ctypes.c_void_p()
        self.driver.check(
            L.cuEventCreate(ctypes.byref(self.ev_start), 0), "cuEventCreate"
        )
        self.driver.check(
            L.cuEventCreate(ctypes.byref(self.ev_stop), 0), "cuEventCreate"
        )
        self.last_kernel_ms = 0.0
        self.spec_module = None
        self.spec_fn = None
        self.spec_compile_ms = 0.0
        self.reference = ReferenceSolver()
        self.info = (
            f"{self.name} sm_{self.major.value}{self.minor.value}, "
            f"{self.sm_count.value} SMs, {self.blocks} blocks x "
            f"{self.block_size} threads, kernel={self.load_kind}"
        )
        if verbose:
            print("[equix] " + self.info)

    # -- setup helpers -------------------------------------------------

    def _load_module(self):
        L = self.driver.lib
        module = ctypes.c_void_p()
        attempts = []
        if (self.major.value, self.minor.value) == (7, 5) and CUBIN_PATH.exists():
            attempts.append(("sm_75 cubin", CUBIN_PATH.read_bytes(), False))
        if PTX_PATH.exists():
            attempts.append(("driver-JIT PTX", PTX_PATH.read_bytes() + b"\0", True))
        for label, data, _is_text in attempts:
            module = ctypes.c_void_p()
            buf = ctypes.create_string_buffer(data, len(data))
            rc = L.cuModuleLoadData(ctypes.byref(module), buf)
            if rc == CUDA_SUCCESS:
                return module, label
        # Last resort: compile the checked-in CUDA source with the toolkit
        # that is present on this image, so the PTX matches its driver.
        source = SOURCE_PATH.read_text()
        ptx = nvrtc_compile_to_ptx(
            source, self.major.value, self.minor.value
        )
        buf = ctypes.create_string_buffer(ptx.encode() + b"\0")
        self.driver.check(
            L.cuModuleLoadData(ctypes.byref(module), buf), "cuModuleLoadData(NVRTC)"
        )
        return module, "NVRTC"

    def _alloc(self, size: int, what: str) -> int:
        ptr = ctypes.c_uint64(0)
        rc = self.driver.lib.cuMemAlloc_v2(
            ctypes.byref(ptr), ctypes.c_size_t(size)
        )
        self.driver.check(rc, f"cuMemAlloc({what}, {size} bytes)")
        return int(ptr.value)

    def _htod(self, dev_ptr: int, host, size: int) -> None:
        if isinstance(host, (bytes, bytearray)):
            host_buf = ctypes.create_string_buffer(bytes(host), len(host))
            ptr = ctypes.cast(host_buf, ctypes.c_void_p)
        else:
            ptr = ctypes.cast(ctypes.pointer(host), ctypes.c_void_p)
        self.driver.check(
            self.driver.lib.cuMemcpyHtoD_v2(
                ctypes.c_uint64(dev_ptr), ptr, ctypes.c_size_t(size)
            ),
            "cuMemcpyHtoD",
        )

    def _dtoh(self, host, dev_ptr: int, size: int) -> None:
        self.driver.check(
            self.driver.lib.cuMemcpyDtoH_v2(
                ctypes.cast(ctypes.pointer(host), ctypes.c_void_p),
                ctypes.c_uint64(dev_ptr),
                ctypes.c_size_t(size),
            ),
            "cuMemcpyDtoH",
        )

    def _zero(self, dev_ptr: int, size: int) -> None:
        self.driver.check(
            self.driver.lib.cuMemsetD8_v2(
                ctypes.c_uint64(dev_ptr), 0, ctypes.c_size_t(size)
            ),
            "cuMemsetD8",
        )

    def _launch(self, fn, grid: int, args: Sequence) -> None:
        vals = []
        for value, ctype in args:
            vals.append(ctype(value))
        params = (ctypes.c_void_p * len(vals))(
            *[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals]
        )
        L = self.driver.lib
        L.cuEventRecord(self.ev_start, None)
        rc = L.cuLaunchKernel(
            fn,
            grid,
            1,
            1,
            self.block_size,
            1,
            1,
            SMEM_TOTAL,
            None,
            params,
            None,
        )
        self.driver.check(rc, "cuLaunchKernel")
        L.cuEventRecord(self.ev_stop, None)
        self.driver.check(L.cuEventSynchronize(self.ev_stop), "cuEventSynchronize")
        ms = ctypes.c_float(0.0)
        rc = L.cuEventElapsedTime(
            ctypes.byref(ms), self.ev_start, self.ev_stop
        )
        if rc == CUDA_SUCCESS:
            self.last_kernel_ms = float(ms.value)

    # -- generic challenge solving ------------------------------------

    def solve_challenges(
        self, challenges: Sequence[bytes], fn=None
    ) -> List[List[Tuple[int, ...]]]:
        """Solve many challenges; output order matches the input.

        HashX rejects roughly one seed in ten thousand.  Those challenges
        produce an empty list, exactly as a zero-solution challenge would.
        """

        output: List[List[Tuple[int, ...]]] = [[] for _ in challenges]
        offset = 0
        while offset < len(challenges):
            chunk = list(challenges[offset : offset + MAX_JOBS])
            n = len(chunk)
            keys = (ctypes.c_uint64 * (n * 4))()
            progs = (ctypes.c_uint64 * (n * 512))()
            valid_jobs = []
            for j, challenge in enumerate(chunk):
                exported = self.reference.export(challenge)
                if exported is None:
                    continue
                k, p = exported
                valid_jobs.append((offset + j, j))
                base_k = j * 4
                for i in range(4):
                    keys[base_k + i] = k[i]
                base_p = j * 512
                for i in range(512):
                    progs[base_p + i] = p[i]
            if valid_jobs:
                self._htod(self.d_keys, keys, ctypes.sizeof(keys))
                self._htod(self.d_prog, progs, ctypes.sizeof(progs))
                self._zero(self.d_results, n * RESULT_SIZE)
                grid = min(self.blocks, n)
                self._launch(
                    fn if fn is not None else self.fn_solve,
                    grid,
                    [
                        (self.d_keys, ctypes.c_uint64),
                        (self.d_prog, ctypes.c_uint64),
                        (self.d_work, ctypes.c_uint64),
                        (self.d_results, ctypes.c_uint64),
                        (n, ctypes.c_uint32),
                    ],
                )
                host_results = (ctypes.c_uint8 * (n * RESULT_SIZE))()
                self._dtoh(host_results, self.d_results, ctypes.sizeof(host_results))
                raw = bytes(host_results)
                for out_index, job in valid_jobs:
                    base = job * RESULT_SIZE
                    count = int.from_bytes(raw[base : base + 4], "little")
                    count = min(count, 8)
                    sols = []
                    for s in range(count):
                        sb = base + 8 + s * 16
                        idx = tuple(
                            int.from_bytes(raw[sb + 2 * i : sb + 2 * i + 2], "little")
                            for i in range(8)
                        )
                        if self.reference.verify(chunk[job], idx) == 0:
                            sols.append(idx)
                    output[out_index] = sols
            offset += n
        return output

    def compile_specialized(self, challenge: bytes) -> float:
        """NVRTC-compile a kernel with HashX's 512 instructions unrolled.

        The fixed-challenge JIT path takes a few seconds on a Colab T4.  It is
        useful for repeated solves of one challenge, while the Tor nonce loop
        uses the generic interpreter because every nonce changes the program.
        Returns the compile time in milliseconds.
        """

        from .jit import generate_specialized_source

        exported = self.reference.export(challenge)
        if exported is None:
            raise ValueError("HashX rejected this challenge seed")
        _keys, prog = exported
        source = generate_specialized_source(prog)
        t0 = time.perf_counter()
        ptx = nvrtc_compile_to_ptx(source, self.major.value, self.minor.value)
        module = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(ptx.encode() + b"\0")
        self.driver.check(
            self.driver.lib.cuModuleLoadData(ctypes.byref(module), buf),
            "cuModuleLoadData(specialized)",
        )
        fn = ctypes.c_void_p()
        self.driver.check(
            self.driver.lib.cuModuleGetFunction(
                ctypes.byref(fn), module, b"equix_solve_kernel"
            ),
            "cuModuleGetFunction(specialized)",
        )
        if getattr(self, "spec_module", None):
            self.driver.lib.cuModuleUnload(self.spec_module)
        self.spec_module = module
        self.spec_fn = fn
        self.spec_compile_ms = (time.perf_counter() - t0) * 1000.0
        return self.spec_compile_ms

    def solve_challenge(
        self, challenge: bytes, specialized: bool = False
    ) -> List[Tuple[int, ...]]:
        if specialized:
            self.compile_specialized(challenge)
            return self.solve_challenges([challenge], fn=self.spec_fn)[0]
        return self.solve_challenges([challenge])[0]

    def benchmark_fixed(
        self,
        challenge: bytes,
        jobs: int = 1024,
        repeats: int = 3,
        specialized: bool = False,
    ) -> Dict:
        """Kernel-only throughput for ``jobs`` copies of one challenge.

        The HashX program is exported once, so this measures the GPU kernel
        (all 65536 hashes per job plus all matching stages), not CPU prep.
        """

        n = max(1, min(int(jobs), MAX_JOBS))
        exported = self.reference.export(challenge)
        if exported is None:
            raise ValueError("HashX rejected this challenge seed")
        k, p = exported
        keys = (ctypes.c_uint64 * (n * 4))()
        progs = (ctypes.c_uint64 * (n * 512))()
        for j in range(n):
            for i in range(4):
                keys[j * 4 + i] = k[i]
            for i in range(512):
                progs[j * 512 + i] = p[i]
        self._htod(self.d_keys, keys, ctypes.sizeof(keys))
        self._htod(self.d_prog, progs, ctypes.sizeof(progs))
        times = []
        host_results = (ctypes.c_uint8 * (n * RESULT_SIZE))()
        fn = self.fn_solve
        compile_ms = None
        if specialized:
            compile_ms = self.compile_specialized(challenge)
            fn = self.spec_fn
        for _ in range(max(1, int(repeats))):
            self._zero(self.d_results, n * RESULT_SIZE)
            self._launch(
                fn,
                min(self.blocks, n),
                [
                    (self.d_keys, ctypes.c_uint64),
                    (self.d_prog, ctypes.c_uint64),
                    (self.d_work, ctypes.c_uint64),
                    (self.d_results, ctypes.c_uint64),
                    (n, ctypes.c_uint32),
                ],
            )
            times.append(self.last_kernel_ms)
        self._dtoh(host_results, self.d_results, ctypes.sizeof(host_results))
        raw = bytes(host_results)
        first_count = min(int.from_bytes(raw[0:4], "little"), 8)
        first_sols = []
        for s in range(first_count):
            sb = 8 + s * 16
            first_sols.append(
                tuple(
                    int.from_bytes(raw[sb + 2 * i : sb + 2 * i + 2], "little")
                    for i in range(8)
                )
            )
        best = min(times)
        result = {
            "jobs": n,
            "kernel_ms": times,
            "best_ms": best,
            "nonces_per_s": n / (best / 1000.0),
            "hashes_per_s": (n * 65536.0) / (best / 1000.0),
            "first_solutions": first_sols,
        }
        if compile_ms is not None:
            result["specialized"] = True
            result["compile_ms"] = compile_ms
        return result

    # -- Tor hs_pow_solve loop ----------------------------------------

    def solve_tor(
        self,
        prefix: bytes,
        effort: int,
        nonce: Optional[bytes] = None,
        initial_chunk: int = 64,
        max_chunk: int = 4096,
        max_attempts: Optional[int] = None,
        time_limit: Optional[float] = None,
    ) -> Optional[Dict]:
        """Find one Tor PoW solution, or return None on limit exhaustion.

        ``prefix`` is the challenge prefix P || ID || C (80 bytes), ``effort``
        is Tor's effort E, and ``nonce`` is the 16-byte starting nonce (random
        if omitted).  The returned dict has the same fields Tor carries in
        ``hs_pow_solution_t`` plus timing information.
        """

        if len(prefix) != PREFIX_LEN:
            raise ValueError("prefix must be exactly 80 bytes")
        if effort <= 0:
            raise ValueError("effort must be positive")
        if nonce is None:
            nonce = os.urandom(NONCE_LEN)
        if len(nonce) != NONCE_LEN:
            raise ValueError("nonce must be exactly 16 bytes")
        if initial_chunk < 1 or max_chunk < 1:
            raise ValueError("chunk sizes must be positive")

        start = time.perf_counter()
        chunk_size = max(1, min(int(initial_chunk), MAX_JOBS))
        attempts = 0
        chunks = 0
        while True:
            if time_limit is not None and time.perf_counter() - start >= time_limit:
                return None
            if max_attempts is not None and attempts >= max_attempts:
                return None
            n = chunk_size
            if max_attempts is not None:
                n = min(n, max_attempts - attempts)
            if n <= 0:
                return None

            keys = (ctypes.c_uint64 * (n * 4))()
            progs = (ctypes.c_uint64 * (n * 512))()
            nonces = (ctypes.c_uint8 * (n * NONCE_LEN))()
            valid = 0
            for j in range(n):
                ch = build_challenge(prefix, nonce, effort)
                exported = self.reference.export(ch)
                if exported is not None:
                    k, p = exported
                    for i in range(4):
                        keys[valid * 4 + i] = k[i]
                    for i in range(512):
                        progs[valid * 512 + i] = p[i]
                    for i in range(NONCE_LEN):
                        nonces[valid * NONCE_LEN + i] = nonce[i]
                    valid += 1
                nonce = increment_nonce(nonce)
            attempts += n
            chunks += 1
            if valid > 0:
                self._htod(self.d_keys, keys, valid * 32)
                self._htod(self.d_prog, progs, valid * 4096)
                self._htod(self.d_nonces, nonces, valid * NONCE_LEN)
                self._htod(self.d_prefix, prefix, PREFIX_LEN)
                self._zero(self.d_hit, TOR_HIT_SIZE)
                self._zero(self.d_stop, 4)
                self._launch(
                    self.fn_tor,
                    min(self.blocks, valid),
                    [
                        (self.d_keys, ctypes.c_uint64),
                        (self.d_prog, ctypes.c_uint64),
                        (self.d_nonces, ctypes.c_uint64),
                        (self.d_prefix, ctypes.c_uint64),
                        (self.d_work, ctypes.c_uint64),
                        (self.d_hit, ctypes.c_uint64),
                        (self.d_stop, ctypes.c_uint64),
                        (valid, ctypes.c_uint32),
                        (effort, ctypes.c_uint32),
                    ],
                )
                host = (ctypes.c_uint8 * TOR_HIT_SIZE)()
                self._dtoh(host, self.d_hit, TOR_HIT_SIZE)
                raw = bytes(host)
                found = int.from_bytes(raw[0:4], "little")
                if found:
                    hit_nonce = raw[28:44]
                    idx = tuple(
                        int.from_bytes(raw[12 + 2 * i : 14 + 2 * i], "little")
                        for i in range(8)
                    )
                    challenge = build_challenge(prefix, hit_nonce, effort)
                    packed = pack_solution(idx)
                    if self.reference.verify(challenge, idx) != 0:
                        raise RuntimeError("GPU returned an invalid EquiX solution")
                    if not effort_ok(challenge, packed, effort):
                        raise RuntimeError("GPU returned a solution that fails Tor's effort test")
                    return {
                        "nonce": hit_nonce,
                        "effort": effort,
                        "seed_head": prefix[PSTRING_LEN + 32 : PSTRING_LEN + 32 + 4],
                        "equix_solution": packed,
                        "idx": idx,
                        "job": int.from_bytes(raw[4:8], "little"),
                        "attempts": attempts,
                        "chunks": chunks,
                        "kernel_ms": self.last_kernel_ms,
                        "elapsed_s": time.perf_counter() - start,
                    }
            chunk_size = min(max(chunk_size * 2, 1), max_chunk, MAX_JOBS)
            if time_limit is None and max_attempts is None and chunks >= 100000:
                return None

    def close(self) -> None:
        L = getattr(self, "driver", None)
        if L is None:
            return
        lib = L.lib
        for name in ("d_work", "d_prog", "d_keys", "d_nonces", "d_prefix",
                     "d_results", "d_hit", "d_stop"):
            ptr = getattr(self, name, 0)
            if ptr:
                lib.cuMemFree_v2(ctypes.c_uint64(ptr))
                setattr(self, name, 0)
        for ev in ("ev_start", "ev_stop"):
            e = getattr(self, ev, None)
            if e:
                lib.cuEventDestroy_v2(e)
                setattr(self, ev, None)
        if getattr(self, "module", None):
            lib.cuModuleUnload(self.module)
            self.module = None
        if getattr(self, "spec_module", None):
            lib.cuModuleUnload(self.spec_module)
            self.spec_module = None
        ref = getattr(self, "reference", None)
        if ref is not None:
            ref.close()
            self.reference = None

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass
