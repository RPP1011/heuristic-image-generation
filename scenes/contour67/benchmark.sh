#!/bin/bash
set -eu
source env.sh
sha256sum contour.py contour_ops.py runtime/stream.py trial.py fit.py prior.zip fields.zip poses.zip geometry.json catalog.json parts.zip strokes.zip vectors.zip holdout.json natural.json > frozen.txt
pids=()
for m in vista intact voted contour accent;do
 python -u trial.py "$m" &
 pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
echo RENDERED
