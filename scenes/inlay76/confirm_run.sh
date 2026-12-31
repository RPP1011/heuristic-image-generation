#!/bin/bash
set -eu
source env.sh
bash archives.sh
pids=()
for m in glaze align pair reflow;do
 python -u confirm_run.py "$m" &
 pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
python confirm_run.py merge
(
 cd confirm
 ln -sfn ../aesthetic.pth aesthetic.pth
 ../gpu/bin/python -u ../judge.py clip natural
)
cp confirm/natural_scores.json confirm_scores.json
echo SCORED
