#!/bin/bash
set -eu
source env.sh
python backtest.py
(cd probe; ../gpu/bin/python ../judge.py clip fresh)
python backtest.py --report
python -m zipfile -c probe.zip probe/{decisions,fresh_hashes,fresh_scores}.json WORDNET-LICENSE.txt
