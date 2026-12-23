#!/bin/sh
set -eu
umask 077
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c PLAN.sha256
sha256sum --quiet -c frozen.sha256
sha256sum --quiet -c FOLLOWUP.sha256
sha256sum --quiet -c followcode.sha256
work=$(mktemp -d "$PWD/recheck-XXXXXXXX")
export HOME="$work" TMPDIR="$work" XDG_CACHE_HOME="$work"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONPATH
case "${1:-offline}" in
    offline|folds) rec=records ;;
    train) rec="$work/records"; python -u run.py "$rec" ;;
    *) echo 'Use offline, folds or train'; exit 1 ;;
esac
python audit.py "$rec" "$work/results"
python compare.py "$work/results" "$work/comparison.csv"
if [ "${1:-offline}" != train ]; then
    for f in results/*.csv; do cmp "$f" "$work/$f";done
    cmp comparison.csv "$work/comparison.csv"
fi
if [ "${1:-offline}" != offline ];then
    python crosscheck.py "$rec" "$work/oof"
fi
if [ "${1:-offline}" = train ];then
    after="$work/followrecords"
    python -u follow.py "$after"
else
    after=followrecords
fi
python followaudit.py "$after" "$work/followresults"
python ablate.py "$work/followresults"
python compare_follow.py "$work/followresults" "$work/extra.csv"
if [ "${1:-offline}" != train ]; then
    for f in followresults/*.csv; do cmp "$f" "$work/$f";done
    cmp extra.csv "$work/extra.csv"
fi
if [ "${1:-offline}" != offline ];then
    python followcheck.py "$after" "$work/followoof"
fi
echo "Verified. Separate output in $work"
