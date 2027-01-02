#!/bin/sh
# Defensive detector run: at most 3 CPU threads, writes only under $OUT.
# Usage (from ml/):  sh run_defensive.sh [DATA_ROOT]
set -eu
D=${1:-$HOME/sortie-ml-data}
OUT=$D/defensive_today
PY=.venv/bin/python
FROZEN=$D/results_v2
[ -d "$D/in_v2" ] && [ -d "$FROZEN" ] || { echo "missing $D/in_v2 or $FROZEN" >&2; exit 1; }
[ ! -e "$OUT/results" ] || { echo "$OUT/results exists; move it aside first" >&2; exit 1; }
mkdir -p "$OUT/data" "$OUT/results"

threads() {
    export OMP_NUM_THREADS="$1" MKL_NUM_THREADS="$1" OPENBLAS_NUM_THREADS="$1"
    export VECLIB_MAXIMUM_THREADS="$1"
}

date
threads 1  # three generator processes, one thread each
$PY -m sortie_ml.defensive.generate train --base "$D/in_v2" --out "$OUT/data"
date
threads 3
$PY -m sortie_ml.defensive.train --base "$D/in_v2" --faulted "$OUT/data/train_faulted" \
    --frozen "$FROZEN" --out "$OUT/results"
date
# held-out flights are generated only after models and thresholds are written
threads 1
$PY -m sortie_ml.defensive.generate heldout --out "$OUT/data"
date
threads 3
$PY -m sortie_ml.defensive.evaluate --data "$OUT/data" --frozen "$FROZEN" \
    --models "$OUT/results" --out "$OUT/results/summary.json" \
    --real reused_dev="$D/px4/logs" reused_test="$D/px4/logs_test" \
    reused_test2="$D/px4/logs_test2"
date
echo DEFENSIVE_DONE
