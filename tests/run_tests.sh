#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

APP="./bin/equix-solver"
TOR_CHALLENGE="546f7220687320696e74726f207631000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f0000000000000000000000000000000000000001"
TOR_CHALLENGE_12="546f7220687320696e74726f207631000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f0c00000000000000000000000000000000000001"

./build/tests/test_ref

# The exact CUDA solver core, executed as a 96-thread CPU mirror.  It checks
# HashX against Tor's C implementation, every solution with equix_verify, and
# the kernel BLAKE2b against Tor's BLAKE2b.
out="$(./build/tests/cpu_mirror 3031323334353637383930313233343536373839)"
grep -q "count=5 cpu_count=5" <<<"$out"
grep -q "4803 6775 c5c9 d1b0 1bc3 e4f6 4027 f5ad" <<<"$out"

out="$(./build/tests/cpu_mirror 61)"
grep -q "count=3 cpu_count=3" <<<"$out"
grep -q "2227 a173 365a b47d 1bb2 a077 0d5e f25f" <<<"$out"

out="$(./build/tests/cpu_mirror "$TOR_CHALLENGE")"
grep -q "count=" <<<"$out"
if grep -q "INVALID" <<<"$out"; then
    echo "$out" >&2
    exit 1
fi

# Regression: a self-pair solution in coarse bucket 128 used to add CARRY
# twice and emit an invalid solution.
out="$(./build/tests/cpu_mirror "$TOR_CHALLENGE_12")"
grep -q "count=1 cpu_count=1" <<<"$out"
grep -q "3be4 6c8a 91fc a303 6489 ab55 9d10 ce0e" <<<"$out"

sol="$($APP solve --text '01234567890123456789' --cpu 2>/dev/null | head -n 1)"
test "$sol" = "4803 6775 c5c9 d1b0 1bc3 e4f6 4027 f5ad"

sol="$($APP solve --challenge "$TOR_CHALLENGE" --cpu 2>/dev/null | head -n 1)"
packed=""
for w in $sol; do
    lo="${w:2:2}"
    hi="${w:0:2}"
    packed+="${lo}${hi}"
done
$APP verify --challenge "$TOR_CHALLENGE" --solution "$packed" \
    | grep -q "equix_result=0"

echo "ALL CPU TESTS PASSED"
