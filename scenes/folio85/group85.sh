#!/bin/bash
set -eu
source env.sh
mkdir -p group85
cp natural.json holdout.json aesthetic.pth group85/
python group85.py natural &
a=$!
python group85.py fresh
wait "$a"
for g in natural fresh;do
 (cd group85;../gpu/bin/python ../judge.py clip "$g")
 for v in hashes changed scores;do cp "group85/${g}_$v.json" "group85_${g}_$v.json";done
done
(cd group85;../gpu/bin/python ../judge.py detect natural)
cp group85/natural_boxes.json group85_natural_boxes.json
python group85.py report
echo GROUPED
