"""Measure retention of the source photo's brightness structure before scene transforms."""
from pathlib import Path
import json,base64,gzip,sys
import numpy as np

def measure():
    from fit import fetch
    import zipfile,cv2,io
    from PIL import Image
    cv2.setNumThreads(1)
    src=json.loads(Path('../fusion/sources.json').read_text())
    ids={s['instance'] for v in src.values() for group in v for s in group['sources']}
    with zipfile.ZipFile('anno.zip') as z:
        rows={r['id']:r for r in json.load(z.open('annotations/instances_train2017.json'))['annotations'] if r['id'] in ids}
    bank=json.loads(gzip.decompress(b''.join(f.read_bytes() for f in sorted(Path('ranks').glob('*.chunk')))))
    y=np.array([.299,.587,.114])
    out=[]
    for name,vs in src.items():
        for j,v in enumerate(vs):
            for k,p in enumerate(v['sources']):
                r=rows[p['instance']]
                pic=np.array(Image.open(io.BytesIO(fetch(p))).convert('RGB'))
                x,b,w,h=r['bbox']
                mat=np.array([[120/w,0,4-x*120/w],[0,120/h,4-b*120/h]])
                rgb=cv2.warpAffine(pic,mat,(128,128))
                if p['mirror']:rgb=rgb[:,::-1]
                obj=bank[name][j][k]
                field=np.frombuffer(base64.b64decode(obj['field']),'B').reshape(128,128)
                # Exclude pixels whose original RGB was replaced with nearest interior RGB.
                valid=cv2.erode((field>0).astype('B'),np.ones((3,3),'B'))>0
                lum=rgb[valid]@y
                # Pre-clipping Y is identical for own-palette and chroma-only transfer.
                q=np.clip((field[valid].astype(float)-1)/254*32-.5,0,31)
                approx=np.interp(q,np.arange(32),np.array(obj['palette'])@y)
                corr=float(np.corrcoef(lum,approx)[0,1]) if min(lum.std(),approx.std())>0 else None
                out.append([name,p['instance'],len(q),float(np.mean(abs(lum-approx))),corr])
    assert len(out)==336
    Path('fidelity.json').write_text(json.dumps(out,separators=(',',':'))+'\n')

def report():
    a=json.loads(Path('fidelity.json').read_text())
    valid=[v[4] for v in a if v[4] is not None]
    print('objects',len(a),'median luma MAE',np.median([v[3] for v in a]),'nonconstant',len(valid),'median Pearson',np.median(valid))

if __name__=='__main__':
    if '--measure' in sys.argv:measure()
    report()
