#!/bin/bash
set -eu
source env.sh
mkdir -p order
python order.py
for f in holdout.json natural.json fresh_targets.json aesthetic.pth;do ln -sfn "../$f" order/$f;done
(
 cd order
 for job in clip detect;do
  for g in natural fresh;do ../gpu/bin/python ../judge.py "$job" "$g";done
 done
)
python order.py --report
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
with ZipFile('order.zip','w') as z:
 for f in sorted(Path('order').glob('*_*.json')):
  if not f.is_symlink():z.writestr(ZipInfo(f.name),f.read_bytes(),compress_type=ZIP_DEFLATED)
PY
echo ORDERED
