#!/bin/bash
set -eu
source env.sh
mkdir -p controls
for f in holdout.json natural.json fresh_targets.json aesthetic.pth;do ln -sfn "../$f" controls/$f;done
python ablate.py coarse &
p=$!
python ablate.py unbound
wait "$p"
python ablate.py merge
(
 cd controls
 for job in clip detect;do
  for g in natural fresh;do ../gpu/bin/python ../judge.py "$job" "$g";done
 done
)
python ablate.py report
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
with ZipFile('controls.zip','w') as z:
 for f in sorted(Path('controls').glob('*_*.json')):
  if not f.is_symlink():z.writestr(ZipInfo(f.name),f.read_bytes(),compress_type=ZIP_DEFLATED)
PY
echo CONTROLLED
