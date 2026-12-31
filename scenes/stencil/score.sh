#!/bin/bash
set -eu
source env.sh
python join.py
for g in fresh focus natural;do
    gpu/bin/python -u ../motif/judge.py clip "$g"
    gpu/bin/python -u ../motif/judge.py detect "$g"
done
python presence.py
gpu/bin/python -u reuse.py
echo SCORED
