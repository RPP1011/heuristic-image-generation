#!/bin/bash
set -eu
source env.sh
mkdir -p extra
python -u extra.py
cd extra
for f in natural fresh natural_aspect.json holdout.json natural.json fresh_targets.json aesthetic.pth;do ln -sfn ../$f "$f";done
for g in natural fresh;do
 ../gpu/bin/python -u ../../motif/judge.py clip "$g"
 ../gpu/bin/python -u ../../motif/judge.py detect "$g"
 cp "${g}_scores.json" "../${g}_aspect_scores.json"
 cp "${g}_boxes.json" "../${g}_aspect_boxes.json"
done
../gpu/bin/python -u ../keypoints.py
cp keypoints.json ../aspect_keypoints.json
echo EXTRA