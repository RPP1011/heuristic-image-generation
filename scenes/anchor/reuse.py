"""Check for matches to known training photos under the renderer's spatial transforms."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
from build import packed

def measure():
    import cv2
    cv2.setNumThreads(1)
    def load(path,sha):
        raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        return cv2.resize(img,(128,128),interpolation=cv2.INTER_AREA).astype('f')/255
    def blocks(arr):
        return np.stack(arr).reshape(-1,8,16,8,16,3).transpose(1,3,0,2,4,5).reshape(64,len(arr),-1)
    donors=[];ids=[]
    for v in json.loads(Path('../habitat/sources.json').read_text()).values():
        for p in v:
            x=load(Path('cache')/('%012d.jpg'%p['image']),p['sha256'])
            donors.extend((x,x[:,::-1]))
            ids.extend((p['image'],p['image']))
    assert len(set(ids))==160
    donors=blocks(donors)
    # Require actual spatial variation in the donor. Constant color alone is weak evidence.
    contrast=np.sqrt(donors.reshape(64,320,256,3).var(2).mean(2))
    with packed('archive') as a:
        hashes={k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
        used={r['key']:[x['image'] for x in r['program']['background']['sources']]
              for r in map(json.loads,a.extractfile('traces.jsonl')) if r['method']=='anchor'}
    keys=sorted(used)
    out={}
    for m in ['gather','anchor','aligned','shift','reference']:
        if m in ['aligned','shift']:
            hashes.update({m+'/'+k+'.png':h for k,h in json.loads(Path(m+'.json').read_text()).items()})
        paths=[m+'/'+k+'.png' for k in keys]
        examples=blocks([load(Path('out')/p,hashes[p]) for p in paths])
        d=((examples**2).sum(2)[:,:,None]+(donors**2).sum(2)[:,None,:]-2*(examples@donors.transpose(0,2,1)))/768
        whole=np.sqrt(d.mean(0).clip(min=0))
        d=np.where(contrast[:,None,:]>=.05,d,np.inf)
        distances=np.sqrt(d.min(2).clip(min=0))
        winners=np.array(ids)[d.argmin(2)]
        out[m]=[]
        for j,k in enumerate(keys):
            member=np.isin(winners[:,j],used[k])
            out[m].append([k,float(whole[j].min()),int(ids[whole[j].argmin()]),
              *[int(((distances[:,j]<threshold)&mask).sum())
                for threshold in [.04,.08] for mask in [True,member]]])
        print(m,flush=True)
    Path('reuse.json').write_text(json.dumps(out,indent=1)+'\n')
    report()
def report():
    print('method, minimum / median image RMS, percent of tiles matched / to selected donors at .04 and .08')
    for m,rows in json.loads(Path('reuse.json').read_text()).items():
        assert len(rows)==192
        full=[t[1] for t in rows]
        print(m,np.round([min(full),np.median(full)],4),np.round(np.mean([r[3:] for r in rows],0)*100/64,3))
if __name__=='__main__':{'measure':measure,'report':report}[sys.argv[1]]()
