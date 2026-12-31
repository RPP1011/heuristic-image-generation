#!/bin/bash
set -eu
source env.sh
bash archives.sh
sha256sum enact.py motion.py learn.py verbs.npz lexicon.json focus.json tailor.py drape.py bodies.npz bodyfit.py context.py neighbors.py corpus.npz runtime/vista.py runtime/gesture.py alloy.py prepare.py runtime/stream.py trial.py fit.py framing.py modes.json fields.zip poses.zip geometry.json catalog.json parts.zip strokes.zip vectors.zip holdout.json natural.json > frozen.txt
pids=()
for m in atelier scramble pose layout enact;do
 python -u trial.py "$m" &
 pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
echo RENDERED
