#!/bin/bash
set -eu
source env.sh
sha256sum actor.py gesture.py trial.py fit.py axis.py bundle.py axis.json poses.zip geometry.json catalog.json parts.zip strokes.zip vectors.zip holdout.json natural.json > frozen.txt
pids=()
for m in space idle gesture joint reach bundle;do
 python -u trial.py "$m" &
 pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
echo RENDERED