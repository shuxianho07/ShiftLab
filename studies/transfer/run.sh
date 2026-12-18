#!/usr/bin/env bash
set -euo pipefail
dest="${1:-transfer-results}"
mkdir "$dest"
out=$(cd "$dest" && pwd)
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../.. && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JOBS="${JOBS:-3}"
python3 training.py "$out/transfer"
python3 score.py "$out/transfer"
python3 linear.py "$out/transfer"
python3 check_transfer.py "$out/transfer"
python3 nonlinear.py "$out/nonlinear"
python3 check_nonlinear.py "$out/nonlinear"
python3 routed.py "$out/selection"
python3 check_selection.py "$out/selection"
python3 pooled.py "$out/selection"
python3 budget.py "$out/budget"
python3 verify.py "$out"
