"""The Tor hidden-service proof-of-work encoding and effort test."""

from __future__ import annotations

import hashlib
import struct
from typing import Iterable, Optional, Sequence

PSTRING = b"Tor hs intro v1\x00"
PSTRING_LEN = 16
ID_LEN = 32
SEED_LEN = 32
NONCE_LEN = 16
EFFORT_LEN = 4
PREFIX_LEN = PSTRING_LEN + ID_LEN + SEED_LEN          # 80
NONCE_OFFSET = PREFIX_LEN
CHALLENGE_LEN = PREFIX_LEN + NONCE_LEN + EFFORT_LEN  # 100
SOLUTION_LEN = 16
HASH_LEN = 4


def build_prefix(blinded_id: bytes, seed: bytes) -> bytes:
    """Return P || ID || C, the 80-byte prefix shared by every nonce."""

    if len(blinded_id) != ID_LEN:
        raise ValueError("blinded_id must be 32 bytes")
    if len(seed) != SEED_LEN:
        raise ValueError("seed must be 32 bytes")
    return PSTRING + blinded_id + seed


def build_challenge(prefix: bytes, nonce: bytes, effort: int) -> bytes:
    """Return Tor's EquiX challenge C || N || E (100 bytes)."""

    if len(prefix) != PREFIX_LEN:
        raise ValueError("prefix must be 80 bytes")
    if len(nonce) != NONCE_LEN:
        raise ValueError("nonce must be 16 bytes")
    if not 0 <= effort <= 0xFFFFFFFF:
        raise ValueError("effort must fit in uint32")
    return prefix + nonce + struct.pack(">I", effort)


def increment_nonce(nonce: bytes) -> bytes:
    """Tor increments the 16-byte nonce as a little-endian integer."""

    if len(nonce) != NONCE_LEN:
        raise ValueError("nonce must be 16 bytes")
    value = int.from_bytes(nonce, "little") + 1
    return (value & ((1 << 128) - 1)).to_bytes(NONCE_LEN, "little")


def pack_solution(idx: Sequence[int]) -> bytes:
    if len(idx) != 8:
        raise ValueError("an Equi-X solution has exactly 8 indices")
    return b"".join(int(x).to_bytes(2, "little") for x in idx)


def unpack_solution(raw: bytes) -> tuple[int, ...]:
    if len(raw) != SOLUTION_LEN:
        raise ValueError("packed solution must be 16 bytes")
    return tuple(int.from_bytes(raw[i : i + 2], "little") for i in range(0, 16, 2))


def effort_ok(challenge: bytes, solution: bytes, effort: int) -> bool:
    """Tor's ``validate_equix_challenge`` (R * E <= UINT32_MAX)."""

    if len(challenge) != CHALLENGE_LEN:
        raise ValueError("Tor challenge must be 100 bytes")
    if len(solution) != SOLUTION_LEN:
        raise ValueError("packed solution must be 16 bytes")
    digest = hashlib.blake2b(challenge + solution, digest_size=HASH_LEN).digest()
    r = int.from_bytes(digest, "big")
    return r * int(effort) <= 0xFFFFFFFF


def effort_value(challenge: bytes, solution: bytes) -> int:
    """The R value in Tor's test (big-endian first four digest bytes)."""

    if len(challenge) != CHALLENGE_LEN:
        raise ValueError("Tor challenge must be 100 bytes")
    if len(solution) != SOLUTION_LEN:
        raise ValueError("packed solution must be 16 bytes")
    digest = hashlib.blake2b(challenge + solution, digest_size=HASH_LEN).digest()
    return int.from_bytes(digest, "big")
