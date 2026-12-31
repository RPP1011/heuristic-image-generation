#!/bin/bash
set -eu
source env.sh
python manifest.py contrast
# The older focus scorer already implements the consecutive pair margins.
mkdir -p paired
(
 cd paired
 ln -sfn ../contrast.json focus.json
 ln -sfn ../contrast focus
 ln -sfn ../contrast_hashes.json focus_hashes.json
 ../gpu/bin/python -u ../../motif/judge.py clip focus
 cp focus_scores.json ../contrast_scores.json
 cp aesthetic.pth ../
)
python manifest.py focus
gpu/bin/python -u ../motif/judge.py clip focus
gpu/bin/python -u ../contrast59/binding.py
python manifest.py fresh
gpu/bin/python -u ../motif/judge.py clip fresh
gpu/bin/python -u ../motif/judge.py detect fresh
echo SCORED