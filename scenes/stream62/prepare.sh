#!/bin/bash
set -eu
source env.sh
ln -sfn ../motif/anno.zip anno.zip
python sample.py
python prompts.py
python ../motif/targets.py
echo PROMPTS