#!/bin/bash
set -eu
source env.sh
pids=()
for m in infill lexical shuffled atlas visual;do
  python trial.py "$m" confirm &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid";done
ln -sfn ../extra/fresh/reference confirm/reference
python supplement.py prepare
gpu/bin/python judge.py clip confirm
python supplement.py report
echo SUPPLEMENT