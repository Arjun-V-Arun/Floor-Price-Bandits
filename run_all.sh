#!/usr/bin/env bash
# Reproduce every number and figure in the README (about 5 minutes on a laptop CPU).
set -euo pipefail
python -m pytest -q
for s in s0_bernoulli s1_market s2_floor_bandits s3_predicted_floor s4_drift s5_ab_test; do
  echo "=== $s"
  python -m experiments.$s
done
