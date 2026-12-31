#!/bin/bash
set -eu
source env.sh
python trial.py placed confirm repeat86 &
pid=$!
python trial.py cutwork confirm repeat86
wait "$pid"
ln -sfn ../extra/fresh/reference confirm/reference
python supplement.py prepare
for g in confirm repeat86;do gpu/bin/python judge.py clip "$g";done
python supplement.py report
echo SUPPLEMENT
