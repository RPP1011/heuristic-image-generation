#!/bin/bash
set -eu
source env.sh
bash score.sh
python results.py
python compare.py
python metadata.py
python repeat.py
echo COMPLETE
