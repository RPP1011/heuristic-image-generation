"""Package raw data for offline evaluation."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from manifest import METHODS
files=['audit.json','ground.json','fresh_boxes.json','fresh_presence.json','reference.jsonl','natural.jsonl']
for g in ('fresh','natural'):
    files.extend(g+'_'+m+'.json' for m in [*METHODS[:-1],'scores','hashes'])
with ZipFile('logs.zip','w') as z:
    for f in files:
        z.writestr(ZipInfo(f),Path(f).read_bytes(),compress_type=ZIP_DEFLATED)
print('LOGS',len(files))
