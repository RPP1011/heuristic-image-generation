#!/bin/bash
set -eu
source env.sh
pids=()
for g in natural fresh focus;do
 python -u cap.py "$g" &
 pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
echo RENDERED
