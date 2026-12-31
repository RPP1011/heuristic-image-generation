#!/bin/bash
set -eu
source env.sh
sha256sum atlas.zip motif.zip press.zip lexicon.json position.json splice.py compose.py trial.py bank.py sample.py ../motif/{press,motif,plan,mathops,scenery}.py > frozen.txt
python sample.py
sha256sum holdout.json >> frozen.txt
python ../motif/targets.py
echo FROZEN
# Serial primary runs, then the auxiliary ablations.
gpu/bin/python -u ../motif/reference.py
python -u trial.py press
python -u trial.py splice
python -u trial.py stage
echo TIMED
python -u trial.py single &
one=$!
python -u trial.py blend &
two=$!
python -u trial.py straight &
three=$!
python -u trial.py words
wait "$one"
wait "$two"
wait "$three"
python join.py
echo JOINED
gpu/bin/python -u ../motif/judge.py clip fresh
gpu/bin/python -u ../motif/judge.py detect fresh
gpu/bin/python -u reuse.py
echo SCORED
