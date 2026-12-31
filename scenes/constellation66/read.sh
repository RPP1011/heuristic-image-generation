#!/bin/bash
set -eu
source env.sh
python read_trial.py
gpu/bin/python read_judge.py clip focus
gpu/bin/python read_judge.py detect focus
echo DONE
