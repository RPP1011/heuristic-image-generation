#!/bin/bash
set -eu
source env.sh
bash archives.sh
sha256sum alloy.py prepare.py runtime/stream.py trial.py glaze.py shader.py materials.zip fit.py learn.py pieces.py inlay.py inlay.zip sources76.zip framing.py modes.json fields.zip poses.zip geometry.json catalog.json parts.zip strokes.zip vectors.zip holdout.json natural.json > frozen.txt
pids=()
for m in joint glaze align catalog blocks inlay cross;do
 python -u trial.py "$m" &
 pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
echo RENDERED
