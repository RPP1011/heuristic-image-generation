#!/bin/bash
set -eu
source env.sh
cd ../motif
python ../anchor/coco.py
python -u plan.py
python -u catalog.py
python -u catalog.py --replay
python -u fit.py
python -u press.py
sed 's@  holdout.json$@  confirm/holdout.json@' confirm/frozen.txt | sha256sum -c -
cd ../splice55
for f in cache anno.zip groups.json;do ln -sfn ../motif/$f $f;done
echo TRAINED
