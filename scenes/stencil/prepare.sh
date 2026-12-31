#!/bin/bash
set -eu
export PYTHONPATH="$PWD/../splice55:$PWD/../motif${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cp ../tandem/focus.json focus.json
ln -sfn ../motif/anno.zip anno.zip
sha256sum warp.py stencil.py ../tandem/model.json ../splice55/splice.py ../motif/{motif,mathops,plan,scenery}.py sample.py natural.py > frozen.txt
python sample.py
python natural.py
python ../motif/targets.py
sha256sum focus.json natural.json holdout.json >> frozen.txt
echo SAMPLED
