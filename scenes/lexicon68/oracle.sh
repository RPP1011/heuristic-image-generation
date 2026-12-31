#!/bin/bash
set -eu
source env.sh
python oracle.py hint &
a=$!
python oracle.py wrong &
b=$!
wait "$a"
wait "$b"
python oracle.py join
(cd oracle; ../gpu/bin/python ../judge.py clip focus; ../gpu/bin/python ../judge.py detect focus)
python oracle.py report
python -m zipfile -c oracle.zip oracle/{hint,wrong,focus_hashes,focus_scores,focus_boxes}.json
echo ORACLE
