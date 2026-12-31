#!/bin/bash
set -eu
dir=$(mktemp -d ../vista-smoke-XXXXXX)
cp prepare.py env.sh field.py fit.py paintfield.py trial.py vista.py words.py fields.zip benchmark.sh "$dir"
python - "$dir" <<'PY'
import sys,json
from pathlib import Path
for name in ['holdout.json','natural.json']:
    Path(sys.argv[1],name).write_text(json.dumps(json.loads(Path(name).read_text())[:2]))
PY
(
 cd "$dir"
 bash benchmark.sh
 sha256sum -c frozen.txt
 python - <<'PY'
from pathlib import Path
import json,hashlib
for group in ('natural','fresh'):
    for m in ('fusion','random','gesture','single','vista'):
        rows=json.loads(Path('../vista65',group+'_'+m+'.json').read_text())
        for i in range(2):
            for j in range(2):
                k=f'{i:02d}-{j}'
                data=Path(group,m,k+'.png').read_bytes()
                assert hashlib.sha256(data).hexdigest()==rows[k]['sha']
print('40 exact renders')
PY
)
