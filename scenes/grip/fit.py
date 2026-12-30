"""Recover normalized outlines for the existing 2,400 poses from COCO train2017.
Derive joint preferences from geometry only. No validation inputs or photographs.
"""
from pathlib import Path
import json,zipfile,hashlib,gzip,io,math
from collections import defaultdict,Counter
import ijson,cv2,numpy as np
GROUPS={'wrist':[5,6],'ankle':[11,12],'hip':[7,8]}

def simplify(segs,origin,scale):
    contours=[]
    for raw in segs:
        p=(np.asarray(raw,dtype=np.float32).reshape(-1,2)-origin)*scale
        if len(p)<3 or cv2.contourArea(p)<2:continue
        p=cv2.approxPolyDP(p,max(.55,.004*max(np.ptp(p,axis=0))),True)
        if len(p)>=3:contours.append(np.rint(p).astype(int).reshape(-1,2).tolist())
    return contours

def distances(outlines,joints):
    polys=[np.array(s,np.float32) for s in outlines]
    return [min(abs(cv2.pointPolygonTest(s,tuple(map(float,joints[i])),True)) for s in polys for i in ids)
            for ids in GROUPS.values()]

def main():
    cv2.setNumThreads(1)
    raw=Path('../clay/poses.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='4e7a19900a38988df60b02d7f9c2918e840968469f3861db2874b0eab585b479'
    poses={p['id']:p for p in json.loads(raw)}
    out={};stats=defaultdict(list)
    with zipfile.ZipFile('anno.zip') as z:
        def items(f,key='annotations'):
            with z.open('annotations/'+f+'_train2017.json') as src:
                yield from ijson.items(src,key+'.item',use_float=True)
        selected={}
        for a in items('person_keypoints'):
            i=a['image_id']
            if i not in poses or a['num_keypoints']<15:continue
            k=a['keypoints'];x,y,w,h=a['bbox'];s=210/max(w,h)
            norm=[[round((k[3*j]-x)*210/max(w,h)),round((k[3*j+1]-y)*210/max(w,h))] for j in [0,*range(5,17)]]
            if norm!=poses[i]['joints']:continue
            selected[i]=(a['id'],np.array([x,y],dtype=np.float32),s)
            out[i]={'props':{},'body':simplify(a['segmentation'],selected[i][1],s)}
        assert len(selected)==len(poses),(len(selected),len(poses))
        classes={c['id']:c['name'] for c in items('instances','categories')}
        for a in items('instances'):
            i=a['image_id'];name=classes[a['category_id']]
            if i not in selected or a['iscrowd'] or name not in poses[i]['boxes']:continue
            _,origin,s=selected[i]
            x,y,w,h=a['bbox']
            q=[round((x+w/2-float(origin[0]))*s),round((y+h/2-float(origin[1]))*s),round(max(w,h)*s)]
            if max(abs(v-u) for v,u in zip(q,poses[i]['boxes'][name]))>1:continue
            shapes=simplify(a['segmentation'],origin,s)
            if shapes:out[i]['props'][name]=shapes
    for i,row in out.items():
        for name,polys in row['props'].items():
            stats[name].append(distances(polys,poses[i]['joints']))
    # Each observation votes softly for proximity to a wrist, ankle or hip.
    # Look up the strongest association at inference, keeping all rates.
    rules={}
    for name,observations in sorted(stats.items()):
        d=np.asarray(observations)
        rates=np.exp(-d/13.).mean(0)
        rules[name]=dict(n=len(d),near=dict(zip(GROUPS,np.round(rates,5).tolist())),
                         group=list(GROUPS)[int(np.argmax(rates))],
                         median=np.round(np.median(d,0),2).tolist())
    print('actors',len(out),'props',sum(map(len,stats.values())))
    for name in ['umbrella','baseball bat','tennis racket','skateboard','bicycle','bench']:
        print(name,rules.get(name))
    Path('rules.json').write_text(json.dumps(rules,indent=1)+'\n')
    data=json.dumps(out,sort_keys=True,separators=(',',':')).encode()
    with io.BytesIO() as buf:
        with gzip.GzipFile(fileobj=buf,mode='wb',mtime=0) as gz:gz.write(data)
        blob=buf.getvalue()
    folder=Path('outlines');folder.mkdir(exist_ok=True)
    for j,pos in enumerate(range(0,len(blob),465000)):
        (folder/f'c{j:02d}.chunk').write_bytes(blob[pos:pos+465000])
    print(len(blob),hashlib.sha256(blob).hexdigest(),'DONE')
if __name__=='__main__':main()
