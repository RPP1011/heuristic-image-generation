#!/bin/bash
set -eu
source env.sh
pids=()
for m in cutwork close vote infill blend weave;do
 python -u trial.py "$m" &
 pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
echo RENDERED
