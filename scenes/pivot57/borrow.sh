#!/bin/bash
set -eu
source env.sh
mkdir -p extra
for g in focus natural;do
    ln -sfn ../"$g" extra/"$g"
    ln -sfn ../"$g".json extra/"$g".json
    python -u borrow.py "$g" free &
    pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
echo BORROWED
