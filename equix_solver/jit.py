"""Program-specialized JIT source generator for a fixed Equi-X challenge.

The generic kernel interprets HashX, which is what Tor's nonce loop needs
because changing the nonce changes the HashX seed.  When one challenge is
solved many times, the 512-instruction program can instead be unrolled into
straight-line CUDA C with compile-time register indices.  The generated
function is dropped into cuda/equix_kernel.cu and compiled by NVRTC.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence

ROOT = Path(__file__).resolve().parent.parent
SOURCE_PATH = ROOT / "cuda" / "equix_kernel.cu"
BEGIN = "/* BEGIN HASHX_EVAL */"
END = "/* END HASHX_EVAL */"

_OPNAMES = {
    0: "UMULH_R",
    1: "SMULH_R",
    2: "MUL_R",
    3: "SUB_R",
    4: "XOR_R",
    5: "ADD_RS",
    6: "ROR_C",
    7: "ADD_C",
    8: "XOR_C",
    9: "TARGET",
    10: "BRANCH",
}


def decode(prog: Sequence[int]):
    out = []
    for ins in prog[:512]:
        ins = int(ins)
        out.append(
            (
                ins & 0xFF,
                (ins >> 8) & 7,
                (ins >> 11) & 7,
                (ins >> 14) & 0xFFFFFFFF,
            )
        )
    return out


def _s64_hex(imm32: int) -> str:
    v = imm32 & 0xFFFFFFFF
    if v & 0x80000000:
        v -= 1 << 32
    return f"0x{v & 0xFFFFFFFFFFFFFFFF:016x}ULL"


def generate_hashx_eval(prog: Sequence[int]) -> str:
    insns = decode(prog)
    # Pass 1: all branch jump targets (target + 1 in Tor's for-loop).
    labels = set()
    target = 0
    for pc, (op, _d, _s, _imm) in enumerate(insns):
        if op == 9:
            target = pc
        elif op == 10:
            labels.add(target + 1)

    lines: List[str] = []
    a = lines.append
    a(BEGIN)
    a("__device__ __forceinline__ u64 hashx_eval(const u64* prog, u32 code_size,")
    a("                                           u64 k0, u64 k1, u64 k2, u64 k3,")
    a("                                           u32 input)")
    a("{")
    a("    /* Program-specialized: 512 instructions unrolled, r[] indices constant. */")
    a("    (void)prog;")
    a("    (void)code_size;")
    a("    u64 r[8];")
    a("    u32 result = 0;")
    a("    int branch_enable = 1;")
    a("")
    a("    hashx_expand(k0, k1, k2, k3, input, r);")
    target = 0
    for pc, (op, dst, src, imm) in enumerate(insns):
        if pc in labels:
            a(f"L_{pc}: ;")
        d = dst & 7
        s = src & 7
        if op == 0:
            a(f"    r[{d}] = __umul64hi(r[{d}], r[{s}]);")
            a(f"    result = (u32)r[{d}];")
        elif op == 1:
            a(f"    r[{d}] = (u64)__mul64hi((long long)r[{d}], (long long)r[{s}]);")
            a(f"    result = (u32)r[{d}];")
        elif op == 2:
            a(f"    r[{d}] *= r[{s}];")
        elif op == 3:
            a(f"    r[{d}] -= r[{s}];")
        elif op == 4:
            a(f"    r[{d}] ^= r[{s}];")
        elif op == 5:
            sh = imm & 63
            a(f"    r[{d}] += r[{s}] << {sh};")
        elif op == 6:
            sh = imm & 63
            if sh:
                a(f"    r[{d}] = (r[{d}] >> {sh}) | (r[{d}] << {64 - sh});")
        elif op == 7:
            a(f"    r[{d}] += {_s64_hex(imm)};")
        elif op == 8:
            a(f"    r[{d}] ^= {_s64_hex(imm)};")
        elif op == 9:
            target = pc
        elif op == 10:
            a(f"    if (branch_enable && (result & 0x{imm:08x}u) == 0u) {{")
            a(f"        branch_enable = 0;")
            a(f"        goto L_{target + 1};")
            a(f"    }}")
        else:
            raise ValueError(f"unknown HashX opcode {op} at {pc}")
    a("")
    a("    return hashx_finalize(r, k0, k1, k2, k3);")
    a("}")
    a(END)
    return "\n".join(lines)


def generate_specialized_source(
    prog: Sequence[int], base_source: str | None = None
) -> str:
    """Return the full CUDA source with hashx_eval specialized to ``prog``."""

    if base_source is None:
        base_source = SOURCE_PATH.read_text()
    if BEGIN not in base_source or END not in base_source:
        raise ValueError("the CUDA source has no HASHX_EVAL marker region")
    start = base_source.index(BEGIN)
    end = base_source.index(END) + len(END)
    replacement = generate_hashx_eval(prog)
    return base_source[:start] + replacement + base_source[end:]
