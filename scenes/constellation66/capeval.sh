#!/bin/bash
set -eu
source env.sh
for g in natural fresh focus;do
 gpu/bin/python cap_judge.py clip "$g"
 gpu/bin/python cap_judge.py detect "$g"
done
python cap_results.py
echo FINISHED
