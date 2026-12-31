#!/bin/bash
set -eu
source env.sh
for g in fresh focus natural;do
    python join.py "$g"
    gpu/bin/python -u ../motif/judge.py clip "$g"
    if [ "$g" = fresh ];then gpu/bin/python -u ../motif/judge.py detect fresh;fi
done
gpu/bin/python -u binding.py
gpu/bin/python -u reuse.py
python results.py
echo SCORED
