#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
python -u source.py 12 | tee motif_fetch.log
python -u motifs.py fit check train val | tee motif_extract.log
python -u fit_motifs.py | tee fitm.log
python -u atlas.py | tee atlas.log
python pattern_viewer.py
if python -c 'import json;d=json.load(open("motif_check.json"));assert d["pair_motif"][0]>d["pair"][0]'; then
    python -u predict.py --cache | tee cache_m.log
    python -u classify_motifs.py --validate | tee evalm.log
else
    echo 'No gain on confirmation. Skipping transfer.'
fi
python verify_motifs.py
