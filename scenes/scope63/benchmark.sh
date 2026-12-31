#!/bin/bash
set -eu
source env.sh
sha256sum scope.py links.py geometry.json contrast.json focus.json holdout.json catalog.json parts.zip strokes.zip vectors.zip > frozen.txt
pids=()
for m in guided scoped bound link;do
    python -u trial.py "$m" &
    pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
echo RENDERED