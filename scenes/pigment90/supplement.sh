#!/bin/bash
set -eu
source env.sh
pids=()
for m in infill neutral fixed pigment reverse relief;do
  python trial.py "$m" confirm &
  pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
ln -sfn ../extra/fresh/reference confirm/reference
python -c "from manifest import check;check('confirm')"
gpu/bin/python judge.py clip confirm
gpu/bin/python judge.py detect confirm
python intervene.py
echo SUPPLEMENT