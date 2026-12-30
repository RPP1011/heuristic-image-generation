"""Estimate support sites from captioned panoptic masks, with separate validation."""
import json,zipfile,re,shutil,sys,hashlib,base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2
sys.path[:0]=['../forms','..']
from fit import download,ROOT
from credits import credit
cv2.setNumThreads(1)
SOFT=('blanket','pillow','rug')
SUPPORTS=('bed','couch','chair','dining table','bench',*SOFT)
ALIASES={'table':'dining table','desk':'dining table','sofa':'couch','armchair':'chair',
    'kitten':'cat','puppy':'dog','teddy':'teddy bear','bear toy':'teddy bear',
    'cellphone':'cell phone','phone':'cell phone','tv remote':'remote','bag':'handbag',
    'cushion':'pillow','carpet':'rug','computer':'laptop','mug':'cup'}
def read(split):
    with zipfile.ZipFile('anno.zip') as f:
        c=json.loads(f.read('annotations/captions_'+split+'2017.json'))
    imgs={r['id']:r for r in c['images']}
    with zipfile.ZipFile('masks.zip') as f:
        path='annotations/panoptic_'+split+'2017'
        zfile=Path(split+'.zip')
        if not zfile.exists():
            with f.open(path+'.zip') as s,zfile.open('wb') as d:shutil.copyfileobj(s,d)
        meta=json.loads(f.read(path+'.json'))
    mapping={'table-merged':'dining table','rug-merged':'rug'}
    names={r['id']:mapping.get(r['name'],r['name']) for r in meta['categories']}
    lookup={a:a for a in names.values()}
    lookup.update(ALIASES)
    lex={**lookup,**{k+'s':v for k,v in lookup.items()}}
    candidates=defaultdict(set)
    for r in c['annotations']:
        tokens=re.findall('[a-z]+',r['caption'].lower())
        for j,w in enumerate(tokens):
            if w not in ('on','atop') or not j:continue
            def noun(i):
                return lex.get(' '.join(tokens[i:i+2]),lex.get(tokens[i]))
            a=next((noun(i) for i in range(j-1,max(-1,j-7),-1) if noun(i)),None)
            b=next((noun(i) for i in range(j+1,min(j+9,len(tokens))) if noun(i) in SUPPORTS),None)
            if a and b and a!=b and a!='person':candidates[r['image_id']].add((a,b))
    print(split,'candidate images',len(candidates))
    return imgs,meta['annotations'],names,candidates

def grid(z,r,split):
    buf=z.read('panoptic_'+split+'2017/'+r['file_name'])
    b,g,a=cv2.imdecode(np.frombuffer(buf,np.uint8),1).astype('i').transpose(2,0,1)
    return a+g*256+b*65536

def observation(G,src,dst):
    x,y,w,h=src['bbox']
    l,t,W,H=dst['bbox']
    u=(x+w/2-l)/W
    v=(y+h-t)/H
    if not -.1<u<1.1 or not -.12<v<1.15:return
    mask=(G==src['id']).astype(np.uint8)
    surface=(G==dst['id']).astype(np.uint8)
    # Contact evidence is the visible support immediately under the silhouette.
    xs=np.flatnonzero(mask.any(0))
    if len(xs)<5:return
    ys=mask.shape[0]-1-np.argmax(mask[::-1,xs],axis=0)
    steps=np.arange(1,1+max(4,round(.025*max(W,H))))[:,None]
    touching=surface[(ys[None,:]+steps).clip(0,mask.shape[0]-1),xs].any(0)
    if touching.mean()<.06:return
    hit=np.stack([(xs[touching]-l)/W,(ys[touching]-t)/H],1)
    hist=np.histogram2d(hit[:,1],hit[:,0],bins=12,range=((0,1),(0,1)))[0]
    return [np.log(max(w,h)/max(W,H)),u,v,touching.mean()],hist/max(hist.sum(),1)

def mine(split):
    imgs,rows,names,choices=read(split)
    excluded={p.get('image') for p in json.loads(Path('prompts.json').read_text())}
    examples=[]
    fabrics=defaultdict(list)
    with zipfile.ZipFile(split+'.zip') as z:
        for r in sorted(rows,key=lambda x:x['image_id']):
            k=r['image_id']
            if k in excluded:continue
            if k not in choices and split!='train':continue
            by={}
            for s in r['segments_info']:
                if s['iscrowd'] or s['area']<350 or min(s['bbox'][2:])<12:continue
                n=names[s['category_id']]
                if n not in by or s['area']>by[n]['area']:by[n]=s
            if split=='train' and imgs[k]['license'] in (4,5):
                for n in SOFT:
                    if n not in by:continue
                    s=by[n]
                    x,y,w,h=s['bbox'];im=imgs[k]
                    touches=sum([x==0,y==0,x+w>=im['width'],y+h>=im['height']])
                    rank=np.log(s['area'])+.8*s['area']/(w*h)-1.9*touches-.6*abs(np.log(w/h)-.5)
                    fabrics[n].append((rank,k,s,r['file_name']))
            if k not in choices:continue
            G=None
            for a,b in sorted(choices[k]):
                if a not in by or b not in by:continue
                if G is None:G=grid(z,r,split)
                obs=observation(G,by[a],by[b])
                if obs:examples.append((k,a,b,*obs))
    print(split,len(examples),'qualifying pairs', {n:len(v) for n,v in fabrics.items()})
    return examples,imgs,fabrics

def soft_atlas(imgs,fabrics):
    atlas={};refs={};seen=set()
    with zipfile.ZipFile('train.zip') as z:
        for n in SOFT:
            atlas[n]=[]
            for rank,k,s,f in sorted(fabrics[n],reverse=True):
                if k in seen:continue
                im=imgs[k]
                if not download(dict(im=im)):continue
                x,y,w,h=s['bbox']
                photo=ROOT/im['file_name']
                bgr=cv2.imread(str(photo),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)[y:y+h,x:x+w]
                mask=(grid(z,dict(file_name=f),'train')[y:y+h,x:x+w]==s['id']).astype('uint8')
                mask=cv2.resize(mask,(224,224),interpolation=cv2.INTER_NEAREST)
                count,cc,stats,_=cv2.connectedComponentsWithStats(mask)
                if count<=1:continue
                m=(cc==1+stats[1:,4].argmax()).astype('uint8')
                if m.mean()<.4:continue
                kept=cv2.erode(m,np.ones((5,5),np.uint8))
                rgb=cv2.resize(bgr,(224,224))
                _,idx=cv2.distanceTransformWithLabels(1-kept,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
                lut=np.zeros((1+int(kept.sum()),3),np.uint8)
                lut[idx[kept>0]]=rgb[kept>0]
                hull=cv2.convexHull(cv2.findNonZero(m))
                alpha=cv2.fillConvexPoly(np.zeros_like(m),hull,255)
                pix=np.dstack([lut[idx],alpha])
                data=cv2.imencode('.webp',pix,[cv2.IMWRITE_WEBP_QUALITY,78])[1]
                key='fabric'+str(k)
                atlas[n].append(dict(id=key,aspect=w/h,pixels=base64.b64encode(data).decode()))
                refs[key]=dict(image_id=k,image=im['file_name'],source=im['flickr_url'],license=im['license'],
                               sha256=hashlib.sha256(photo.read_bytes()).hexdigest())
                seen.add(k)
                if len(atlas[n])>=4:break
            assert atlas[n],n
    with ThreadPoolExecutor(6) as ex:refs=dict(ex.map(credit,refs.items()))
    return atlas,refs

def main():
    train,imgs,patterns=mine('train')
    valid,_,_=mine('val')
    assert not {r[0] for r in train}&{r[0] for r in valid}
    groups=defaultdict(list)
    for k,a,b,v,h in train:
        for key in ('*',b,a+'|'+b):groups[key].append((v,h))
    stats={}
    for key,rows in sorted(groups.items()):
        x,h=zip(*rows)
        site=cv2.GaussianBlur(np.mean(h,0),(5,5),.85)
        stats[key]=dict(n=len(x),med=np.median(x,0).round(5).tolist(),
            site=(site/max(site.max(),1e-6)*255).round().astype(int).ravel().tolist())
    def predict(a,b):
        row=stats.get(b,stats['*'])
        pair=stats.get(a+'|'+b)
        estimate=np.array(row['med'])
        if pair:estimate+=(np.array(pair['med'])-estimate)*pair['n']/(pair['n']+12)
        return estimate
    err=[];base=[]
    for k,a,b,v,h in valid:
        err.append(np.abs(v-predict(a,b)))
        base.append(np.abs(np.array(v)-stats['*']['med']))
    report=dict(train=len(train),validation=len(valid),train_images=len({k for k,*_ in train}),
                val_images=len({k for k,*_ in valid}),groups={k:r['n'] for k,r in stats.items() if '|' not in k},
                columns=['log span ratio','x center','bottom','contact fraction'],
                mae=np.mean(err,0).tolist(),global_mae=np.mean(base,0).tolist())
    print(report)
    atlas,refs=soft_atlas(imgs,patterns)
    db=dict(stats=stats,fabric=atlas,credits=refs)
    report.update(fabrics=len(refs),attributed=sum(bool(r.get('author')) for r in refs.values()))
    Path('supports.json').write_text(json.dumps(db,separators=(',',':'))+'\n')
    Path('validation.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
