#!/bin/bash
set -eu
source env.sh
python coupling.py fit render
cd empirical
for f in holdout.json natural.json fresh_targets.json aesthetic.pth;do ln -sfn "../$f" "$f";done
for job in clip detect; do
 for g in natural fresh;do ../gpu/bin/python ../judge.py "$job" "$g";done
done
echo EMPIRICAL
