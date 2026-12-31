#!/bin/bash
set -eu
source env.sh
python manifest.py
for g in natural fresh;do
 gpu/bin/python -u ../motif/judge.py clip "$g"
 gpu/bin/python -u ../motif/judge.py detect "$g"
done
gpu/bin/python -u keypoints.py
echo SCORED