#!/bin/bash
set -eu
source env.sh
bash archives.sh
sha256sum alloy.py prepare.py runtime/stream.py trial.py fresco.py paint.py framing.py modes.json fields.zip poses.zip geometry.json catalog.json parts.zip strokes.zip vectors.zip holdout.json natural.json > frozen.txt
pids=()
for m in joint grade round fresco detail ink;do
 python -u trial.py "$m" &
 pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
echo RENDERED
