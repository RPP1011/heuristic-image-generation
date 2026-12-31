#!/bin/bash
set -eu
source env.sh
sha256sum -c frozen.txt
sha256sum fabric.zip outlines.zip wardrobe.json atlas.zip motif.zip learn.py trial.py > appearance.txt
for group in focus natural;do
    python trial.py "$group" straight &
    first=$!
    python trial.py "$group" apart &
    second=$!
    python trial.py "$group" flat &
    third=$!
    python trial.py "$group" stencil
    wait "$first"
    wait "$second"
    wait "$third"
done
echo SUBSETS
python trial.py fresh straight
python trial.py fresh stencil
echo RENDERED
