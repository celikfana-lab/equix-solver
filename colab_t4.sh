#!/usr/bin/env bash
# Run this from the root of a cloned equix-solver repository on a Colab T4.
set -euo pipefail

cd "$(dirname "$0")"

make -j4
make test

echo
echo "== Tor hs_pow_solve loop (effort 1) =="
./bin/equix-solver tor \
  --blinded-id 0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20 \
  --seed 202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f \
  --effort 1 --json

echo
echo "== Fixed-challenge C-emitted PTX JIT throughput =="
./bin/equix-solver bench --jobs 1024 --repeats 3

echo
echo "== 200 distinct challenges, live JIT pipeline =="
./bin/equix-solver stream --count 200 --prefetch 2

echo
echo "== Direct SM75 SASS cubin, full HashX table check =="
./bin/equix-solver stream --count 13 --prefetch 2 --sass --debug-hashes

echo
echo "== Fixed-challenge direct SASS hash throughput =="
./bin/equix-solver bench --jobs 1024 --repeats 3 --sass

echo
echo "== 200 distinct challenges, live direct-SASS pipeline =="
./bin/equix-solver stream --count 200 --prefetch 2 --sass
