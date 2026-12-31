#!/bin/bash
set -eu
source env.sh
pids=()
for m in infill lexical shuffled atlas route hybrid visual;do
 python -u trial.py "$m" &
 pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
echo RENDERED
