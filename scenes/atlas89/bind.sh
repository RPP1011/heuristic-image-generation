#!/bin/bash
set -eu
source env.sh
python bind.py --prepare
ln -sfn ../sprint-weight swap/sprint-weight
python bind.py &
worker=$!
(cd swap;../gpu/bin/python -u ../../motif/reference.py)
wait "$worker"
echo SWAPPED