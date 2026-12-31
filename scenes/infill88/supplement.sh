#!/bin/bash
set -eu
source env.sh
python trial.py cutwork confirm &
a=$!
python trial.py infill confirm &
b=$!
python trial.py weave confirm
wait "$a"
wait "$b"
ln -sfn ../extra/fresh/reference confirm/reference
python supplement.py prepare
gpu/bin/python judge.py clip confirm
python supplement.py report
echo SUPPLEMENT
