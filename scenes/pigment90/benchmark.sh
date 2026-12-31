#!/bin/bash
set -eu
source env.sh
pids=()
for m in infill neutral fixed pigment reverse relief;do
 python -u trial.py "$m" &
 pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
echo RENDERED
