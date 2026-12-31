#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ -f focus-running.log ];then
    until grep -q 'focus complete' focus-running.log; do
        if grep -q Traceback focus-running.log;then tail -40 focus-running.log;exit 1;fi
        sleep 3
    done
else
    python -u trial.py --focus
fi
python -u trial.py
echo RENDERED
for g in fresh focus;do
    gpu/bin/python judge.py clip "$g"
    gpu/bin/python judge.py detect "$g"
done
gpu/bin/python -u keypoints.py
python final.py --pixels
python analysis.py
echo SUCCESS
