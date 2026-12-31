#!/bin/bash
set -eu
source env.sh
python -u space.py
cd spacing
ln -sfn ../contrast.json focus.json
ln -sfn ../aesthetic.pth aesthetic.pth
../gpu/bin/python -u ../../motif/judge.py clip focus
cp focus_scores.json ../space_scores.json
echo EXTRA