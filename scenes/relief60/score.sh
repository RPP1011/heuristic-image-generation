#!/bin/bash
set -eu
source env.sh
for g in fresh focus natural;do
    gpu/bin/python -u ../motif/judge.py clip "$g"
    if [ "$g" = fresh ];then gpu/bin/python -u ../motif/judge.py detect fresh;fi
done
gpu/bin/python -u ../contrast59/binding.py
echo SCORED