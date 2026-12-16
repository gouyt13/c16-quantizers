#!/bin/sh
# Reduced multistart searches for f_{4,D}, D in {16, 64, 200, 768}, run concurrently with
# 6 workers each (24 threads in total), each aligned/compared against C16 at that D's family
# optimum (results/numerics/numerics_finite_d_family_D<D>.json). Run from the repository root.
set -e
PY=${PYTHON:-python}
for D in 16 64 200 768; do
    RG=$($PY -c "import json; r = json.load(open('results/numerics/numerics_finite_d_family_D$D.json'))['results']['D$D']; print(repr(r['rho']), repr(r['gamma']))")
    set -- $RG
    $PY -m experiments.numerics.search --D $D --rho "$1" --gamma "$2" --reps 1 --rand-reps 50 \
        --hop-k 4 --hop-m 16 --polish 3 --cl-df 2e-5 --cl-fp 0.06 --fresh-chunks 4096 \
        --workers 6 --fresh-threads 6 --no-final-medium &
done
wait
