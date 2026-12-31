"""Fit a non-neural silhouette and pose index using COCO training annotations only."""
import cv2,json,math,zipfile,random,re
import numpy as np
from pathlib import Path
from collections import defaultdict
cv2.setNumThreads(1)
CUES={'standing':'standing stands stand upright','seated':'sit sitting sits seated',
    'lying':'lay laying lays lie lying sleeping rests resting asleep',
    'airborne':'fly flying flies jumping airborne jumps soaring',
    'moving':'walking walks running runs moving galloping racing',
    'eating':'eating grazing eats feeding','perched':'perched perching',
    'riding':'riding rider rides ridden mounted','open':'open opened',
    'closed':'closed shut','front':'front frontal head-on','back':'back rear behind',
    'side':'side profile sideways','near':'closeup close-up close portrait',
    'far':'distant distance far away','water':'swimming water ocean lake river',
    'snow':'skiing snow snowy','parked':'parked parking'}
def vector(r):
    x,y,w,h=r['bbox']
    m=np.zeros((64,64),np.uint8)
    for poly in r['segmentation']:
        p=(np.asarray(poly).reshape(-1,2)-[x,y])*[61/w,61/h]+1
        cv2.fillPoly(m,[np.rint(p).astype('i')],1)
    # A global aspect feature and an occupancy grid, with horizontal reflection invariance.
    a=cv2.resize(m.astype(np.float32),(16,16),interpolation=cv2.INTER_AREA)
    aspect=3.8*np.clip(math.log(w/h),-2,2)
    return np.r_[a.ravel(),aspect].astype('f'),m

def nearest(q,bank):
    a=q.copy()
    a[:256]=q[:256].reshape(16,16)[:,::-1].ravel()
    d=np.minimum(((q-bank)**2).sum(1),((a-bank)**2).sum(1))
    return d

def main(audit=None):
    photos=json.loads(Path('../fusion/sources.json').read_text())
    ids={p['instance'] for v in photos.values() for g in v for p in g['sources']}
    with zipfile.ZipFile('anno.zip') as z:
        data=json.load(z.open('annotations/instances_train2017.json'))
        cats={r['id']:r['name'] for r in data['categories']}
        dims={r['id']:(r['width'],r['height']) for r in data['images']}
        pool=defaultdict(list)
        candidates={}
        for r in data['annotations']:
            k=cats[r['category_id']]
            if r['iscrowd'] or k not in photos:continue
            x,y,w,h=r['bbox'];W,H=dims[r['image_id']]
            border=sum(t<=1.5 for t in (x,y,W-x-w,H-y-h))
            if r['id'] in ids:
                candidates[r['id']]=(r,border)
            elif not border and min(w,h)>32 and r['area']>2400:
                pool[k].append(r)
        assert len(candidates)==len(ids)==336
        del data
        rng=random.Random(622591)
        images={r['image_id'] for r,_ in candidates.values()}
        for k in sorted(photos):
            group=[r for r in pool[k] if r['image_id'] not in images]
            pool[k]=rng.sample(group,min(len(group),750))
        needed=images|{r['image_id'] for rows in pool.values() for r in rows}
        caps=defaultdict(list)
        for row in json.load(z.open('annotations/captions_train2017.json'))['annotations']:
            if row['image_id'] in needed:caps[row['image_id']].append(row['caption'].lower())
    output=dict(cues=CUES,groups={},n={})
    rx=[re.compile(r'\b(?:'+'|'.join(words.split())+r')\b') for words in CUES.values()]
    def counts(i):
        return np.array([sum(bool(rule.search(t)) for t in caps[i]) for rule in rx])
    for k,views in sorted(photos.items()):
        rows=pool[k]
        n=len(rows)
        assert n>=12,(k,n)
        bank=np.stack([vector(r)[0] for r in rows])
        labels=np.stack([counts(r['image_id'])>0 for r in rows])
        prior=(labels.sum(0)+1)/(n+2)
        output['n'][k]=n
        if audit is not None:
            audit(k,bank,labels)
        parts=[]
        for v in views:
            for p in v['sources']:
                r,border=candidates[p['instance']]
                q,mask=vector(r)
                d=nearest(q,bank)
                idx=d.argsort()[:min(32,n)]
                local=(labels[idx].sum(0)+10*prior)/(len(idx)+10)
                direct=counts(r['image_id'])
                evidence=np.clip(np.log(local/prior),-1.5,1.5)+np.minimum(direct,2)*.83
                _,_,stats,_=cv2.connectedComponentsWithStats(mask)
                fragments=1-stats[1:,-1].max()/mask.sum()
                x,y,w,h=r['bbox']
                # Flat ends at the bounds can indicate a clipped object even away from the frame.
                flat=max(mask[1].sum(),mask[-2].sum(),mask[:,1].sum(),mask[:,-2].sum())/62
                parts.append(dict(image=p['image'],border=border,fragments=round(float(fragments),4),
                    flat=round(float(flat),4),short=round(min(w,h),1),
                    distance=round(float(np.sqrt(d[idx[:10]].mean())),4),
                    direct=[cue for cue,a in zip(CUES,direct) if a],
                    cues={cue:round(float(val),3) for cue,val in zip(CUES,evidence)}))
        for p in parts:
            relative=p['distance']/np.median([v['distance'] for v in parts])
            # Fixed penalties, capped to keep each alternate reachable.
            cost=1.35*min(2,p['border'])+4*p['fragments']+max(0,p['flat']-.62)
            cost+=.45*max(0,math.log(140/p['short']))+2.1*(relative-1)
            p['quality']=round(float(np.clip(-cost,-4,1.5)),4)
        output['groups'][k]=parts
    Path('model.json').write_text(json.dumps(output,separators=(',',':'))+'\n')
    print(len(photos),len(candidates),sum(output['n'].values()),'training neighbors')
if __name__=='__main__':main()
