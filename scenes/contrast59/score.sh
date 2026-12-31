#!/bin/bash
set -eu
source env.sh
batch=${1:?Specify cpu or sprint}
case "$batch" in cpu|sprint);; *) exit 2;;esac
mkdir -p "$batch"
for f in cache sources.json extra_sources.json wardrobe.json holdout.json natural.json focus.json fresh_targets.json fresh natural focus;do
    ln -sfn ../"$f" "$batch"/"$f"
done
for g in fresh focus natural;do
    python join.py "$g" "$batch"
    (
        cd "$batch"
        ../gpu/bin/python -u ../../motif/judge.py clip "$g"
        if [ "$g" = fresh ];then ../gpu/bin/python -u ../../motif/judge.py detect fresh;fi
    )
done
cd "$batch"
../gpu/bin/python -u ../binding.py
../gpu/bin/python -u ../reuse.py
echo SCORED
