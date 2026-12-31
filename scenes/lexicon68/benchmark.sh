#!/bin/bash
set -eu
source env.sh
sha256sum lexicon.py trial.py fit.py taxonomy.py terms.json tree.json focus.json fields.zip poses.zip geometry.json catalog.json parts.zip strokes.zip vectors.zip holdout.json natural.json > frozen.txt
pids=()
for m in vista ancestry caption lexicon;do
 python -u trial.py "$m" &
 pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
echo RENDERED
