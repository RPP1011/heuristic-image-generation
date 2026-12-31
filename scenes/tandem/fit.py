"""Learn a joint case library from training annotations. No image encoders or evaluation labels."""
from collections import defaultdict,Counter
from pathlib import Path
import json,zipfile,re
import numpy as np
import cv2

CUES={'ride':r'rid(?:e|es|ing)|ridden|cyclist|biking|pedaling|mounted',
      'seat':r'sit|sitting|sits|seated|resting',
      'hand':r'hold|holding|holds|carries|carrying|swinging|gripping|using|reading|pulling',
      'board':r'skateboarder|skateboarding|skating|skater|jump|trick|jumping',
      'stand':r'stands|stand|standing|upright|waiting',
      'walk':r'walking|walks|running|crossing',
      'side':r'next to|beside|near|alongside'}
# Candidate contact groups. The nearest annotated landmarks and verb evidence vary by example.
GROUPS=[[5,6],[7,8],[11,12],[1,2],[0]]
def cue_set(captions):
    return [k for k,r in CUES.items() if re.search(r'\b(?:'+r+r')\b',captions)]

def main(observer=None):
    fields=json.loads(Path('../fusion/sources.json').read_text())
    people=json.loads(Path('../actors/actor_credits.json').read_text())
    omit={r['image_id'] for r in people.values()}
    omit.update(v['image'] for group in fields.values() for view in group for v in view['sources'])
    with zipfile.ZipFile('anno.zip') as z:
        data=json.load(z.open('annotations/person_keypoints_train2017.json'))
        dims={v['id']:(v['width'],v['height']) for v in data['images']}
        actors={}
        for a in data['annotations']:
            i=a['image_id']
            if a['iscrowd'] or a['num_keypoints']<9 or i in omit:continue
            j=np.array(a['keypoints']).reshape(17,3)[[0,*range(5,17)]]
            if j[:,2].min()<1 or (j[:,2]>1).sum()<8:continue
            pts=j[:,:2].astype(float)
            hip=pts[7:9].mean(0);neck=pts[1:3].mean(0)
            u=np.linalg.norm(hip-neck)
            if u<17:continue
            p=(pts-hip)/u
            if np.abs(p).max()>3.7 or max(np.ptp(p,axis=0))>5.4:continue
            if i not in actors or actors[i][0]<a['area']:
                actors[i]=(a['area'],p,hip,u,a['id'])
        del data
        caps=defaultdict(list)
        for a in json.load(z.open('annotations/captions_train2017.json'))['annotations']:
            if a['image_id'] in actors:caps[a['image_id']].append(a['caption'].lower())
        data=json.load(z.open('annotations/instances_train2017.json'))
    names={v['id']:v['name'] for v in data['categories']}
    labels={k:defaultdict(list) for k in fields}
    for a in data['annotations']:
        name=names[a['category_id']]
        if a['iscrowd'] or name not in fields or a['image_id'] not in actors:continue
        x,y,w,h=a['bbox']
        if min(w,h)<9 or a['area']<160:continue
        labels[name][a['image_id']].append(a)
    del data
    def score(i,a):
        _,p,hip,u,person=actors[i]
        x,y,w,h=a['bbox']
        rect=np.array([x+w/2,y+h/2,w,h])
        rect[:2]-=hip
        rect/=u
        if np.linalg.norm(rect[:2])>4.6 or not .35<=max(rect[2:])<=7.2:return
        contours=[np.array(poly,'f').reshape(-1,2) for poly in a['segmentation'] if len(poly)>=6]
        if not contours:return
        # Distance to a polygon, not merely to the enclosing rectangle.
        d=[min(max(0.,-cv2.pointPolygonTest(poly,tuple(q),True)/u) for poly in contours) for q in (p*u+hip)]
        contact=np.array([min(d[k] for k in group) for group in GROUPS])
        edge=min(x,y,dims[i][0]-x-w,dims[i][1]-y-h)
        if contact.min()>2:return
        cues=cue_set(' '.join(caps[i]))
        return dict(image=i,person=person,object=a['id'],j=p.round(3).tolist(),box=rect.round(3).tolist(),
                    distance=contact.round(3).tolist(),terms=cues,edge=bool(edge<2))
    def select(items,limit):
        if not items:return []
        # Preserve common shapes while retaining distinct poses.
        v=np.array([sum(r['j'],[])+r['box']+r['distance'] for r in items])
        v[:,26:30]*=1.7
        v[:,30:]=np.minimum(v[:,30:],1)
        from scipy.spatial import cKDTree
        neighbors=cKDTree(v).query(v,k=min(6,len(v)))[0]
        dense=neighbors.mean(1) if len(v)>1 else np.ones(1)
        quality=-.35*dense-np.array([1.5*r['edge']+min(r['distance']) for r in items])
        chosen=[]
        distance=np.full(len(v),3.)
        for _ in range(min(limit,len(v))):
            j=np.argmax(np.minimum(distance,3.)+quality)
            chosen.append(items[j]);quality[j]=-1e6
            distance=np.minimum(distance,np.linalg.norm(v-v[j],axis=1))
        return chosen
    model={'groups':GROUPS,'patterns':CUES,'pairs':{},'stand':[]}
    stand=[]
    for i,(_,p,hip,u,person) in actors.items():
        if 'stand' in cue_set(' '.join(caps[i])) and p[11:13,1].min()>1.33 and p[0,1]<-1.18 and abs(p[0,0])<.55:
            stand.append(dict(image=i,person=person,j=p.round(3).tolist(),edge=False,distance=[0]*5,box=[0]*4))
    model['stand']=[{k:r[k] for k in ['image','person','j']} for r in select(stand,18)]
    for name,rows in sorted(labels.items()):
        selected=[]
        for i,objects in rows.items():
            candidates=[r for a in objects if (r:=score(i,a)) is not None]
            if candidates:selected.append(min(candidates,key=lambda r:min(r['distance'])+.3*r['edge']))
        if not selected:continue
        if observer is not None:observer(name,selected,rows)
        support=Counter(t for r in selected for t in r['terms'])
        stats=np.array([r['distance'] for r in selected])
        group=np.argmin(np.median(stats,axis=0))
        major=max(('ride','board','seat','hand'),key=lambda k:support[k])
        top=[r for r in selected if major in r['terms'] and r['distance'][group]<.55]
        pack=select(top,12)
        ids={r['image'] for r in pack}
        pack+=select([r for r in selected if r['image'] not in ids],18-len(pack))
        model['pairs'][name]=dict(n=len(selected),support=dict(support),nearest=int(group),rows=pack)
        print(name,len(selected),major,group,len(pack))
    print('stand',len(stand),'classes',len(model['pairs']),'cases',sum(v['n'] for v in model['pairs'].values()))
    Path('model.json').write_text(json.dumps(model,separators=(',',':'))+'\n')
if __name__=='__main__':main()
