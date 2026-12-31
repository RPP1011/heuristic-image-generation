#!/bin/bash
set -eu
source env.sh
gpu/bin/python -u ../motif/reference.py --focus
python -c "from verify3 import check; check('focus')"
gpu/bin/python -u judge.py clip focus
gpu/bin/python -u judge.py detect focus
python view.py focus
echo DONE
