#!/bin/bash
# Runs every search phase in sequence, then scores. Outputs go to eval/out/type-filter/.
set -e
cd "$(dirname "$0")"
OUT="${HELIX_DATA_ROOT:-../..}/eval/out/type-filter"
mkdir -p "$OUT/results"
export KMP_DUPLICATE_LIB_OK=TRUE
PY="${PY:-python}"
$PY search.py mech bc5cdr-dis
for ds in bc5cdr-chem medmentions; do
  for phase in exact ivf mech; do $PY search.py $phase $ds; done
done
$PY score.py bc5cdr-dis bc5cdr-chem medmentions > "$OUT/results/score.log" 2>&1
echo ALL DONE
