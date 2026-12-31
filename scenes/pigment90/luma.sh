#!/bin/bash
set -eu
source env.sh
python luma.py --build
gpu/bin/python judge.py detect repaint
python luma.py
python -m zipfile -c repaint.zip repaint_{boxes,hashes,colors}.json
echo LUMA
