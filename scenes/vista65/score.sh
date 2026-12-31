#!/bin/bash
set -eu
source env.sh
python manifest.py
for g in natural fresh;do gpu/bin/python -u ../motif/judge.py clip "$g";done
gpu/bin/python -u ground.py
gpu/bin/python -u ../motif/judge.py detect fresh
echo SCORED
