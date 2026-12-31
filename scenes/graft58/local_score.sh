#!/bin/bash
set -eu
source env.sh
cd control
../gpu/bin/python -u ../../motif/judge.py clip focus
../gpu/bin/python -u ../binding.py
cd ..
python compare.py
echo FOLLOWUP
