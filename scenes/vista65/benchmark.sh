#!/bin/bash
set -eu
source env.sh
sha256sum field.py fit.py paintfield.py prepare.py trial.py vista.py words.py runtime/scenery.py fields.zip poses.zip geometry.json catalog.json parts.zip strokes.zip vectors.zip holdout.json natural.json > frozen.txt
pids=()
for m in gesture random single fusion vista;do
 python -u trial.py "$m" &
 pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
echo RENDERED
