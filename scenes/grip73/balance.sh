#!/bin/bash
set -eu
source env.sh
python balance.py
cd balanced
for f in holdout.json natural.json fresh_targets.json aesthetic.pth;do ln -sfn "../$f" "$f";done
for job in clip detect; do
 for g in natural fresh;do ../gpu/bin/python ../judge.py "$job" "$g";done
done
../gpu/bin/python ../observe.py
echo BALANCED
