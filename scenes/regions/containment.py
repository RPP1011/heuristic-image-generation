"""Test containment of PACO labels inside the color-based partition. Offline only."""
import base64,gzip,io,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
from build import packed
from analyze import summary

def picture(raw):
    return Image.open(io.BytesIO(base64.b64decode(raw)))
def maps(row):
    ids=np.array(picture(row['labels']),dtype='i')
    ids=ids[:,:,0]+256*ids[:,:,1]
    y,x=np.indices(ids.shape)
    grid=((y//6)*24+(x//6)+1)*(ids>0)
    assert len(np.unique(grid))==len(np.unique(ids))==row['count']+1
    return grid,ids
def measure(part,regions):
    ok=regions>0
    p=part[ok]
    r=regions[ok]
    h=np.zeros((r.max()+1,p.max()+1),int)
    np.add.at(h,(r,p),1)
    pred=h.argmax(1)[r]
    scores=[((pred==j)&(p==j)).sum()/((pred==j)|(p==j)).sum() for j in np.unique(p) if j]
    boundary=[]
    for axis in (0,1):
        left,right=(slice(1,None),slice(None,-1)) if axis==0 else (slice(None),slice(None))
        x,y=(slice(None),slice(None)) if axis==0 else (slice(1,None),slice(None,-1))
        valid=ok[left,x]&ok[right,y]
        boundary.append(np.stack([(part[left,x]!=part[right,y])[valid],(regions[left,x]!=regions[right,y])[valid]]))
    real,approx=np.concatenate(boundary,axis=1)
    agree=(real&approx).sum()
    return [(p==pred).mean(),np.mean(scores),agree/max(1,real.sum()),agree/max(1,approx.sum()),approx.mean()]
def main():
    data=json.loads(gzip.decompress(b''.join(p.read_bytes() for p in sorted(Path('checkpoint').glob('*.chunk')))))
    with packed('../structure/checkpoint') as f:layouts=json.load(f.extractfile('atlas_parts.json'))
    records={}
    usage=defaultdict(set)
    stats=json.loads(Path('fit.json').read_text())
    for key,item in data['items'].items():
        maps(item)
        code=np.frombuffer(base64.b64decode(item['codes']),'<u2')
        scale=np.frombuffer(base64.b64decode(item['gain']),np.uint8)
        for z in np.unique(code[scale>0]):usage[(item['fold'],int(z))].add(item['name'])
    for name,group in layouts.items():
        records[name]=[]
        for s in group:
            truth=picture(s['annotated']['labels']).convert('L').resize((144,144),Image.Resampling.NEAREST)
            pair=maps(data['items'][s['id']])
            records[name].append([measure(np.array(truth),part) for part in pair])
    x=np.array(list(records.values())).mean(1)
    rows={}
    for j,key in enumerate(['accuracy','named_iou','boundary_recall','boundary_precision','fraction_cut']):
        g,r=x[:,:,j].T
        rows[key]=dict(grid=float(g.mean()),regions=float(r.mean()),diff=summary(r-g))
    for group in ['grid','regions','detail']:
        values=[v[group] for v in stats.values()]
        assert np.isfinite(values).all()
    out=dict(classes=len(records),layout_count=sum(map(len,records.values())),metrics=rows,
             fit={k:float(np.mean([r[k] for r in stats.values()])) for k in ('count','grid','regions','detail')},
             active_codes=len(usage),at_least_ten=sum(len(v)>=10 for v in usage.values()))
    Path('containment.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out)
if __name__=='__main__':main()
