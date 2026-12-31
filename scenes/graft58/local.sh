#!/bin/bash
set -eu
source env.sh
mkdir -p control
ln -sfn ../focus control/focus
ln -sfn ../focus.json control/focus.json
python -u local_trial.py
echo LOCAL
