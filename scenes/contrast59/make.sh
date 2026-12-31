#!/bin/bash
set -eu
export PYTHONPATH="$PWD/../graft58:$PWD/../pivot57:$PWD/../stencil:$PWD/../splice55:$PWD/../motif"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ln -sfn ../motif/anno.zip anno.zip
for f in names.json choices.json inferred.json extra_sources.json;do ln -sfn ../graft58/$f $f;done
ln -sfn ../motif/selected.json selected.json
python sample.py
python ../motif/targets.py
echo BROAD
python prompts.py
