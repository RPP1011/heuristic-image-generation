#!/bin/bash
set -eu
source env.sh
python wide.py
python audit_all.py
for g in fresh focus natural;do
    python -u matched_trial.py "$g" matched
done
echo EXTENDED
