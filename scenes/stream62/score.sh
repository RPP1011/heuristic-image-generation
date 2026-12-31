#!/bin/bash
set -eu
source env.sh
python manifest.py
for g in fresh focus;do
    gpu/bin/python -u ../motif/judge.py clip "$g"
    if [ "$g" = fresh ];then gpu/bin/python -u ../motif/judge.py detect fresh;fi
done
gpu/bin/python -u ../contrast59/binding.py
gpu/bin/python -u reuse.py
echo SCORED