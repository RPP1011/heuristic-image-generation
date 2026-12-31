#!/bin/bash
set -eu
source env.sh
bash archives.sh
sha256sum marks.py prepare.py runtime/stream.py trial.py fit.py patterns.zip fields.zip poses.zip geometry.json catalog.json parts.zip strokes.zip vectors.zip holdout.json natural.json > frozen.txt
pids=()
for m in vista wash shuffle sample marks photo;do
 python -u trial.py "$m" &
 pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
echo RENDERED
