"""Equi-X GPU solver with Tor's hidden-service PoW encoding."""

from .reference import ReferenceSolver, build_reference
from .cuda import CudaUnavailable, EquixSolver
from .tor import (
    CHALLENGE_LEN,
    PREFIX_LEN,
    build_challenge,
    build_prefix,
    effort_ok,
    effort_value,
    increment_nonce,
    pack_solution,
    unpack_solution,
)

__all__ = [
    "ReferenceSolver",
    "build_reference",
    "EquixSolver",
    "CudaUnavailable",
    "CHALLENGE_LEN",
    "PREFIX_LEN",
    "build_challenge",
    "build_prefix",
    "effort_ok",
    "effort_value",
    "increment_nonce",
    "pack_solution",
    "unpack_solution",
]
