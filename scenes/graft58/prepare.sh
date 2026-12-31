#!/bin/bash
set -eu
source env.sh
ln -sfn ../motif/anno.zip anno.zip
python sample.py
python ../motif/targets.py
python prompts.py
sha256sum graft.py trial.py name.py extract.py sample.py prompts.py choices.json names.json inferred.json holdout.json natural.json focus.json regions.zip atlas.zip motif.zip outlines.zip fabric.zip extra_sources.json > frozen.txt
echo PREPARED
