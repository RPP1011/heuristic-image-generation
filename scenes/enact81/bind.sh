#!/bin/bash
set -eu
source env.sh
python bind.py render
for g in focus fresh natural;do
 if python -c "from plan import read;import sys;sys.exit(not read('attachment/${g}_edits'))";then
    (cd attachment; ../gpu/bin/python ../judge.py clip "$g")
 fi
done
python bind.py report pack
echo BOUND
