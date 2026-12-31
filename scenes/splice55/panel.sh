#!/bin/bash
set -eu
source env.sh
python -u panels.py
gpu/bin/python -u nouns.py
python panel_report.py
echo COMPLETE
