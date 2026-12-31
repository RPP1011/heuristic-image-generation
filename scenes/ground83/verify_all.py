"""Compare a full CPU rerun to the output hashes archived in logs.zip."""
from manifest import METHODS
from plan import read,sha
from pathlib import Path
import sys,json,zipfile
archive=Path(sys.argv[1]) if len(sys.argv)>1 else Path('logs.zip')
total=0
for g in ('natural','fresh','focus'):
    if archive.is_dir():h=json.loads((archive/(g+'_hashes.json')).read_text())
    else:
        with zipfile.ZipFile(archive) as z:h=json.loads(z.read(g+'_hashes.json'))
    for m in METHODS[:-1]:
        rows=read(g+'_'+m)
        assert set(rows)==set(h[m])
        for k,v in rows.items():
            assert v['sha']==h[m][k][0]==sha(Path(g,m,k+'.png').read_bytes()),(g,m,k)
            total+=1
        print(g,m,len(rows),'exact')
assert total==2080
print(total,'REBUILT')
