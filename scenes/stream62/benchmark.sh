#!/bin/bash
set -eu
source env.sh
sha256sum flow.py stream.py evidence.py stage.py trial.py catalog.json holdout.json focus.json parts.zip strokes.zip vectors.zip > frozen.txt
for group in "intact donor whole" "fixed stream quality" "selected guided stage";do
    pids=()
    for m in $group;do
        python -u trial.py "$m" &
        pids+=("$!")
    done
    for pid in "${pids[@]}";do wait "$pid";done
done
echo RENDERED