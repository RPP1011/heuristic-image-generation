#!/bin/bash
set -euo pipefail
source env.sh
sha256sum relief.py compile.py original_trial.py vectors.zip holdout.json natural.json focus.json | sed 's/  original_trial.py$/  trial.py/' > frozen.txt
pids=()
for m in raster clay print relief;do
    python -u original_trial.py "$m" &
    pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
python manifest.py