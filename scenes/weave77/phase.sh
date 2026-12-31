#!/bin/bash
set -eu
source env.sh
bash archives.sh
mkdir -p follow
python -u phase.py natural &
pid=$!
python -u phase.py fresh
wait "$pid"
cd follow
for f in natural.json holdout.json fresh_targets.json aesthetic.pth;do ln -sfn ../"$f" "$f";done
for g in natural fresh;do
 ../gpu/bin/python -u ../judge.py clip "$g"
 ../gpu/bin/python -u ../judge.py detect "$g"
 cp "$g"_scores.json ../phase_"$g"_scores.json
 cp "$g"_boxes.json ../phase_"$g"_boxes.json
done
echo PHASE-SCORED
