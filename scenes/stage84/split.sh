#!/bin/bash
set -eu
source env.sh
pids=()
for m in solo anchor wash;do python split.py "$m" & pids+=("$!");done
for p in "${pids[@]}";do wait "$p";done
python split.py collect
cp holdout.json aesthetic.pth split/
(cd split;../gpu/bin/python ../judge.py clip fresh)
cp split/fresh_scores.json split_scores.json
cp split/fresh_hashes.json split_hashes.json
python split.py report
echo SPLIT
