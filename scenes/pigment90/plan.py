import json,hashlib
from pathlib import Path
def read(k):return json.loads(Path(k+'.json').read_text())
def save(k,v):Path(k+'.json').write_text(json.dumps(v,sort_keys=True,separators=(',',':'))+'\n')
def sha(b):return hashlib.sha256(b).hexdigest()
