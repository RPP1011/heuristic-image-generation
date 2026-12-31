#!/bin/bash
set -eu
source env.sh
python manifest.py
for g in focus natural fresh;do gpu/bin/python -u judge.py clip "$g";done
for g in focus natural fresh;do gpu/bin/python -u judge.py detect "$g";done
gpu/bin/python -u posture.py
echo SCORED
