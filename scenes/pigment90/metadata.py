"""Store image-level evaluation and program diagnostics independent of the rendered files."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from manifest import METHODS
files=['pairs.json','fresh_presence.json','reference.jsonl','natural.jsonl','focus.jsonl']
for g in ('fresh','natural','focus'):
    files.extend(g+'_'+m+'.json' for m in [*METHODS[:-1],'scores','hashes']+([] if g=='focus' else ['instances','boxes']))
with ZipFile('logs.zip','w') as z:
    for f in files:
        z.writestr(ZipInfo(f),Path(f).read_bytes(),compress_type=ZIP_DEFLATED)
print('LOGS',len(files))
