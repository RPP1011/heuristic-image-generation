"""Exploratory variant. Cluster interaction modes and match each layout's object mask."""
import numpy as np
from pathlib import Path
import cv2,base64,json,zipfile,sys
from scipy.cluster.vq import kmeans2
import fit
def learn():
    current=Path('model.json').read_bytes()
    with zipfile.ZipFile('../tailor/costume.zip') as z:html=z.read('costume.html').decode()
    fields=json.JSONDecoder().raw_decode(html.split('bank.ranks=',1)[1])[0]
    out={}
    def collect(name,cases,rows):
        if len(cases)<5:return
        info=out[name]={}
        pool=[x for g in rows.values() for x in g]
        anns={a['id']:a for a in pool}
        src=[]
        for v in fields[name]:
            for item in v:
                mask=np.frombuffer(base64.b64decode(item['field']),np.uint8).reshape(128,128)>0
                src.append((mask,item['ratio']))
        def align(c):
            a=anns[c['object']]
            x,y,w,h=a['bbox']
            mask=np.zeros((128,128),np.uint8)
            for poly in a['segmentation']:
                q=(np.array(poly).reshape(-1,2)-[x,y])*[127/w,127/h]
                cv2.fillPoly(mask,[np.rint(q).astype(np.int32)],1)
            proposals=[]
            for slot,(tile,ratio) in enumerate(src):
                for flip in (0,1):
                    z=tile[:,::-1] if flip else tile
                    iou=float((mask&z).sum()/(mask|z).sum())
                    cost=1-iou+.23*abs(np.log(ratio*h/w))
                    proposals.append([round(float(cost),5),slot,flip,round(iou,5)])
            return sorted(proposals)[:4]
        for role,site in [('ride',1),('seat',1),('board',2),('hand',0)]:
            group=[c for c in cases if role in c['terms'] and c['distance'][site]<.46 and not c['edge']]
            if len(group)<5:continue
            vectors=[]
            for c in group:
                j=np.array(c['j']);box=np.array(c['box'])
                if box[0]<0:j[:,0]*=-1;box[0]*=-1
                v=np.r_[j.ravel(),1.6*box[:2],1.75*np.log(box[2:]),np.minimum(1,c['distance'])]
                vectors.append(v)
            X=np.array(vectors)
            K=min(5,max(1,len(group)//14))
            means,idx=kmeans2(X,K,iter=24,minit="++",seed=78581)
            choices=[]
            for k,m in enumerate(means):
                ids=np.where(idx==k)[0]
                if not len(ids):continue
                nearest=sorted(ids,key=lambda i:np.linalg.norm(X[i]-m))[:8]
                proposals=[]
                for i in nearest:
                    c=group[i]
                    shapes=align(c)
                    err=float(np.linalg.norm(X[i]-m))
                    fit_cost=err+2*shapes[0][0]+1.2*c['distance'][site]
                    proposals.append((fit_cost,dict(c,shapes=shapes,frequency=len(ids),residual=round(err,4))))
                choices.append(min(proposals,key=lambda q:q[0])[1])
            info[role]=choices
    fit.main(collect)
    assert current==Path('model.json').read_bytes()
    Path('centers.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    print('centers',sum(len(c) for v in out.values() for c in v.values()))
def build():
    html=Path('tandem.html').read_text()
    raw=Path('centers.json').read_text().strip()
    for a,b in [
        ('Tandem studio ·','Prototype studio ·'),('Tandem <i>studio','Prototype <i>studio'),
        ('<select id="pairMode">','<select id="pairMode"><option value="prototype">Prototype · common layouts</option>'),
        ('bank.tandem={','bank.centers='+raw+';\nbank.tandem={'),
        ('  const candidates=db.rows.map(r=>{',"""  const centers=mode==='prototype'&&bank.centers[name]?.[goal];
  const candidates=(centers||db.rows).map(r=>{"""),
        ('rank:cost-.18*gumbel()',"""rank:centers?cost+.28*r.residual+.65*r.shapes[0][0]-.18*Math.log(r.frequency)-.16*gumbel():cost-.18*gumbel()"""),
        ('  const {v,k,ratio}=options.sort',"""  if(centers)for(const z of options){
    const pick=r.shapes.find(q=>q[1]===z.v*3+z.k);
    z.rank=pick?pick[0]+.23*z.rank:5+z.rank;
    z.exemplarFlip=pick?.[2];
  }
  const {v,k,ratio,exemplarFlip}=options.sort"""),
        ('flip:sign<0','flip:exemplarFlip?sign>0:sign<0'),
        ('site,goal,unit,mix,sign,side','site,goal,unit,mix,sign,centers:!!centers,frequency:r.frequency,shapes:r.shapes,side'),
        ("t.mode!=='tandem'||","!['tandem','prototype'].includes(t.mode)||"),
        ("' · object '+t.photo+","' · object '+t.photo+(t.centers?' · cluster '+t.frequency:'')+")
    ]:
        assert html.count(a)==1,(a,html.count(a))
        html=html.replace(a,b)
    Path('prototype.html').write_text(html)
    with zipfile.ZipFile('prototype.zip','w') as z:
        z.writestr(zipfile.ZipInfo('prototype.html',date_time=(2020,1,1,0,0,0)),html.encode(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
if __name__=='__main__':
    if '--fit' in sys.argv:learn()
    build()
