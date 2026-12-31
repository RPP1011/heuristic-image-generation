#!/bin/bash
set -eu
source env.sh
sha256sum -c frozen.txt
python confirm_sample.py --confirm
mkdir -p extra
ln -sfn ../confirm.json extra/holdout.json
ln -sfn ../sprint-weight extra/sprint-weight
(cd extra;../gpu/bin/python -u ../../motif/reference.py)
echo EXTRA
