#!/bin/bash
set -eu
source env.sh
sha256sum contrast.py link.py trial.py learned.json table.json shortlist.json sample.py prompts.py holdout.json natural.json focus.json regions.zip atlas.zip outlines.zip fabric.zip inferred.json names.json motif.zip > frozen.txt
for g in fresh focus natural;do
    pids=()
    for m in blind contrast named single whole transfer;do
        python -u trial.py "$g" "$m" &
        pids+=("$!")
    done
    for pid in "${pids[@]}";do wait "$pid";done
    echo "FINISHED $g"
done
echo RENDERED
