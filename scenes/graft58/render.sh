#!/bin/bash
set -eu
source env.sh
sha256sum -c frozen.txt
for g in fresh focus natural;do
    pids=()
    for m in pivot named shuffled blind graft;do
        python -u trial.py "$g" "$m" &
        pids+=("$!")
    done
    for pid in "${pids[@]}";do wait "$pid";done
    echo "FINISHED $g"
done
echo RENDERED
