#!/bin/sh
# Run from latent_programs after fetching the frozen Quick, Draw! split.
set -eu
export OPENBLAS_NUM_THREADS=1
python3 -B -m unittest discover -s posebank -t .
python3 -B -m posebank.learn
python3 -B -m posebank.pack
node posebank/check.mjs
node posebank/render.mjs
python3 -B -m posebank.plates
python3 -B -m posebank.novelty
python3 -B -m posebank.test_novelty --pairs
python3 -B -m posebank.readout
python3 -B -m posebank.report
python3 -B -m posebank.turns
python3 -B -m posebank.compare
python3 -B -m posebank.split
python3 -B -m posebank.extend
python3 -B -m posebank.extra
node posebank/fit_grid.mjs
python3 -B -m posebank.fit_grid
python3 -B -m posebank.range_fit
python3 -B -m posebank.range_score
