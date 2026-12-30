"""Reproduce the previous geometric parse without consuming category labels."""
import json,sys
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parents[1]/'shoe_grammar'
sys.path.insert(0,str(BASE))
import grammar
BOOK=json.loads((BASE/'grammar.json').read_text())
def data():
    db=np.load(BASE/'masks.npz')
    rows=np.load(BASE/'disks.npy')
    return rows,db['split']
def read():
    path=Path('cache.json')
    if not path.exists() or '--refresh' in sys.argv:
        rows,_=data()
        docs=[grammar.parse(row,BOOK) for row in rows]
        path.write_text(json.dumps(docs))
    return json.loads(path.read_text())
if __name__=='__main__':
    print(len(read()),'programs parsed')
