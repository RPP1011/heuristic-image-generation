from sources import download
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import json,random,hashlib,numpy as np
def fetch():
    rows={q['id']:q for q in json.load(open('round5/photos.json'))}
    h=json.load(open('round5/source_sha256.json'))
    g=json.load(open('round5/manifest.json'))
    p=np.load('round5/context/train.npz')
    b=np.load('round5/work/train_boxes.npy')
    j=np.flatnonzero(p['ids']==104)
    first=[g['train'][u] for u in b[j[np.argsort(-p['scores'][j])],0]]
    order=list(dict.fromkeys(first+g['train']+g['name']+g['cars']+g['bikes']))
    def one(i):
        download(rows[i])
        f=Path(f'photos/{i}.jpg')
        assert f.exists() and hashlib.sha256(f.read_bytes()).hexdigest()==h[str(i)],i
    with ThreadPoolExecutor(22) as pool:
        fs=[pool.submit(one,i) for i in order]
        for j,f in enumerate(as_completed(fs)):
            if f.exception():print('fail',f.exception(),flush=True)
            if j%100==0:print(j,flush=True)
        for f in fs:f.result()
    print(len(rows),'verified')
if __name__=='__main__':fetch()
