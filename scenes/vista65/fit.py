"""Fit a bank of occlusion-filled stuff maps and sparse word associations. Training only."""
from pathlib import Path
import numpy as np, cv2 as cv, json, io, re, zipfile, random, math
from collections import Counter,defaultdict
from words import terms

def fit():
    cv.setNumThreads(1)
    rng=random.Random(651)
    with zipfile.ZipFile('pan.zip') as z:
        a=json.load(z.open('annotations/panoptic_train2017.json'))
        if not Path('maps.zip').exists():Path('maps.zip').write_bytes(z.read('annotations/panoptic_train2017.zip'))
    labels={r['id']:r['name'] for r in a['categories'] if not r['isthing']}
    print(labels,flush=True)
    sizes={r['id']:r['width']*r['height'] for r in a['images']}
    ann={r['image_id']:r for r in a['annotations']}
    by=defaultdict(list)
    words=defaultdict(Counter)
    with zipfile.ZipFile('anno.zip') as z:
        for r in json.load(z.open('annotations/captions_train2017.json'))['annotations']:
            words[r['image_id']].update(terms(r['caption']))
    freq=Counter();hits=defaultdict(Counter);totals=Counter()
    # Fit word -> area-event log lift over ALL captioned training frames.
    for i,r in sorted(ann.items()):
        cats={q['category_id']:q['area']/sizes[i] for q in r['segments_info'] if q['category_id'] in labels}
        freq.update(words[i].keys())
        for c,d in cats.items():
            if d>.06:
                hits[c].update(words[i].keys());totals[c]+=1
            if d>.12 and sum(cats.values())>.55:by[c].append(i)
    lift=defaultdict(dict)
    for c in sorted(hits):
        for w,n in sorted(hits[c].items()):
            if n<10:continue
            v=math.log(n*len(ann)/(totals[c]*freq[w]))*n/(n+15)*min(1,4*n/freq[w])
            if v>.30:lift[w][c]=round(v,4)
    chosen=set()
    for c in sorted(by):
        ids=by[c]
        chosen.update(rng.sample(ids,min(len(ids),220)))
    print(len(chosen),len(lift),flush=True)
    rows=[];raw=[]
    with zipfile.ZipFile('maps.zip') as z:
        files={Path(s).name:s for s in z.namelist()}
        for i in sorted(chosen):
            r=ann[i]
            b=z.read(files[r['file_name']])
            pic=cv.imdecode(np.frombuffer(b,np.uint8),cv.IMREAD_COLOR)
            low=cv.resize(pic,(40,40),interpolation=cv.INTER_NEAREST_EXACT).astype(np.int32)
            code=low[:,:,2]+low[:,:,1]*256+low[:,:,0]*65536
            grid=np.zeros(code.shape,np.uint8)
            for q in r['segments_info']:
                c=q['category_id']
                if c in labels:grid[code==q['id']]=c
            if (grid>0).mean()<.4:continue
            _,idx=cv.distanceTransformWithLabels((grid==0).astype(np.uint8),cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
            grid=cv.medianBlur(grid[grid>0][idx-1],3)
            raw.append(grid.tobytes())
            rows.append([i,sorted(w for w in words[i] if freq[w]>=30)])
    data=dict(labels=labels,lift=lift,rows=rows,n=len(ann),freq={k:v for k,v in sorted(freq.items()) if v>=30})
    with zipfile.ZipFile('fields.zip','w') as z:
        for name,b in [('bank.json',json.dumps(data,separators=(',',':'),sort_keys=True).encode()),('maps.u8',b''.join(raw))]:
            z.writestr(zipfile.ZipInfo(name),b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
    print('TRAINED',len(rows),flush=True)

if __name__=='__main__':fit()
