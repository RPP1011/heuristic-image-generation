#!/bin/bash
set -eu
source env.sh
python -u combine.py
cd extra
cp ../{aesthetic.pth,fresh_targets.json} .
for g in natural fresh;do
    ../gpu/bin/python -u ../../motif/judge.py clip "$g"
    ../gpu/bin/python -u ../../motif/judge.py detect "$g"
done
echo MEASURED
