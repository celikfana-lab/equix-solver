#!/usr/bin/env bash
# GPU smoke test for the target T4. Run from the repository root after make.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== generic/hash JIT solve of a standalone challenge =="
./bin/equix-solver solve --text '01234567890123456789'

echo "== precompiled interpreter CUBIN solve (no JIT, no compiler) =="
./bin/equix-solver solve --text '01234567890123456789' --interpret

echo "== Tor loop =="
./bin/equix-solver tor \
  --blinded-id 0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20 \
  --seed 202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f \
  --effort 1 --json

echo "== benchmark =="
./bin/equix-solver bench --jobs 1024 --repeats 3

echo "ALL GPU CHECKS PASSED"
