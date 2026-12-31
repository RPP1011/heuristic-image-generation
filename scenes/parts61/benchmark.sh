#!/bin/bash
set -eu
source env.sh
sha256sum cut.py parts.py fit.py weights.json trial.py parts.zip vectors.zip strokes.zip holdout.json focus.json natural.json > frozen.txt
pids=()
for m in intact blank matched wrong all scrambled learned learned_all;do
    python -u trial.py "$m" &
    pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
python manifest.py
echo RENDERED