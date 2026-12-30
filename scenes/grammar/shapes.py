"""Construct two banks from COCO polygons. No photo downloader is called."""
from pathlib import Path
import json,base64,sys
import cv2
import numpy as np
sys.path[:0]=['../forms','..']
from fit import read,raster,descriptor,distance,basis

def alpha(row):
    m=raster(row,256)
    a=cv2.GaussianBlur(m*255,(3,3),.64)
    rgba=cv2.merge([np.zeros_like(a)]*3+[a])
    return base64.b64encode(cv2.imencode('.png',rgba,[cv2.IMWRITE_PNG_COMPRESSION,9])[1]).decode()

def occupancy(a):
    # Binary 16 x 16 cells, packed as row bitsets for the JS scorer.
    mask=cv2.imdecode(np.frombuffer(base64.b64decode(a),np.uint8),-1)[:,:,3]
    cell=cv2.resize(mask,(16,16),interpolation=cv2.INTER_AREA)>=128
    return [sum(1<<i for i,t in enumerate(row) if t) for row in cell]

def main():
    db=json.loads(Path('views.json').read_text())
    credits=json.loads(Path('credits.json').read_text())
    exclude={v['image_id'] for v in credits.values()}
    prompts=json.loads(Path('prompts.json').read_text())
    avoid={p['image'] for p in prompts if 'image' in p}
    geometry={}
    for k,rows in sorted(db['catalog'].items()):
        group=[]
        for r in rows['contrast']:
            a=db['bank'][r['key']]
            group.append(dict(key=a['id'],ratio=a['ratio'],mask=occupancy(a['alpha']),
                         sources=[v['source'] for v in db['materials'][a['id']]['matches']]))
        geometry[k]=group
    Path('geometry.json').write_text(json.dumps(geometry,separators=(',',':'))+'\n')
    for split in ['train','val']:
        data=read(split);out={}
        rng=np.random.default_rng(31195)
        for name,refs in geometry.items():
            rows=[r for r in data[name] if r['image_id'] not in (exclude if split=='train' else avoid)]
            assert len(rows)>=3,(split,name,len(rows))
            m,d=descriptor(rows)
            out[name]=[]
            if split=='val':
                # Rank without inspecting textures or generator scores.
                order=sorted(rng.permutation(len(rows)),key=lambda j:rows[j]['touch'])
            for ref in refs:
                if split=='train':
                    a=db['bank'][ref['key']]['alpha']
                    shape=cv2.imdecode(np.frombuffer(base64.b64decode(a),np.uint8),-1)[:,:,3]
                    tgt=cv2.resize(shape,(32,32),interpolation=cv2.INTER_AREA)>=128
                    err=(m!=tgt).mean((1,2))+.095*abs(d-np.log(ref['ratio']))
                    cost=err+np.array([.22*r['touch']+.02*min(len(r['segmentation'])-1,3)+.016*min(2,5000/r['area']) for r in rows])
                    order=np.argsort(cost)
                prior=out[name]
                seen={z['image'] for z in prior}
                ix=next((j for j in order if rows[j]['image_id'] not in seen),None)
                if ix is None:ix=next(j for j in order if rows[j]['id'] not in [z['annotation'] for z in prior])
                row=rows[ix]
                tex=alpha(row)
                entry=dict(id='shape'+str(row['id']),annotation=row['id'],image=row['image_id'],alpha=tex,
                           mask=occupancy(tex),ratio=round(float(np.exp(d[ix])),6))
                if split=='train':entry.update(basis(rows,ix,m,d))
                prior.append(entry)
        Path(split+'.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
        print(split,len(out),len({r['image'] for g in out.values() for r in g}),flush=True)
if __name__=='__main__':main()
