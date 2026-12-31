#!/bin/bash
set -eu
source env.sh
python confirm.py
sha256sum scope.py geometry.json space.py contact.py links.py confirm.json more.py > fixed.txt
mkdir -p confirmation
pids=()
for m in guided scoped bound link space;do
    python -u more.py "$m" &
    pids+=("$!")
done
(
 cd confirmation
 ln -sfn ../sprint-weight sprint-weight
 ln -sfn ../confirm.json holdout.json
 ../gpu/bin/python -u ../../motif/reference.py
 cp reference.jsonl ../confirm.jsonl
 ln -sfn ../confirmation/fresh/reference ../confirm/reference
 ln -sfn ../confirm.json focus.json
 ln -sfn ../confirm focus
 ln -sfn ../aesthetic.pth aesthetic.pth
)
for pid in "${pids[@]}";do wait "$pid";done
python more.py
cd confirmation
../gpu/bin/python -u ../../motif/judge.py clip focus
cp focus_scores.json ../confirm_scores.json
cp focus_hashes.json ../confirm_hashes.json
echo CONFIRMED