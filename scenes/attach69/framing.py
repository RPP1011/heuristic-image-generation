"""Post hoc framing probe on already-scored final PNGs. No input to generation."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from report import interval,read
modes=['full','six','three','tight']
methods=['neutral','anchor','attach']
def crops(im,box):
    l,t,r,b=box
    yield im
    for a in (6,3,1.5):
        w=min(1024,round(max(r-l,b-t)*a))
        x=max(0,min(1024-w,round((l+r-w)/2)))
        y=max(0,min(1024-w,round((t+b-w)/2)))
        yield im.crop((x,y,x+w,y+w))
def measure():
    from PIL import Image
    import torch,open_clip
    ps=read('focus')
    names=sorted(set(v['object'] for v in ps))
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    rows={}
    with torch.inference_mode():
        token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
        labels=model.encode_text(token(['a picture of a '+c for c in names]).cuda(),normalize=True).cpu().numpy()
        for m in methods:
            logs=read('focus_'+m)
            saved={q['key']:q['object_rank'] for q in read('focus_scores') if q['method']==m}
            records=rows[m]={}
            for start in range(0,96,8):
                keys=sorted(logs)[start:start+8]
                batch=[]
                for k in keys:
                    f=Path('focus',m,k+'.png')
                    assert hashlib.sha256(f.read_bytes()).hexdigest()==logs[k]['sha']
                    with Image.open(f) as im:
                        batch.extend(prep(c) for c in crops(im.convert('RGB'),logs[k]['op']['bounds']))
                features=model.encode_image(torch.stack(batch).cuda(),normalize=True).cpu().numpy()
                for k,vecs in zip(keys,features.reshape(8,4,-1)):
                    name=ps[int(k[:2])]['object']
                    row=records[k]={}
                    for mode,vec in zip(modes,vecs):
                        s=labels@vec
                        row[mode]=[1+int((s>s[names.index(name)]).sum()),names[int(s.argmax())]]
                    assert row['full'][0]==saved[k]
    Path('framing_rows.json').write_text(json.dumps(rows,sort_keys=True)+'\n')
def report():
    rows=read('framing_rows')
    out={}
    for m in methods:
        a=np.array([[rows[m][k][f][0]==1 for f in modes] for k in sorted(rows[m])],int)
        assert a.shape==(96,4)
        out[m]=dict(total=a.sum(0).tolist(),wearables=a[:48].sum(0).tolist(),props=a[48:].sum(0).tolist(),
            gain=interval(a[:,3]-a[:,0],np.arange(96)//4,True,12),
            recovered=int(((a[:,0]==0)&(a[:,3]==1)).sum()),lost=int(((a[:,0]==1)&(a[:,3]==0)).sum()))
    print(out)
    Path('framing.json').write_text(json.dumps(dict(modes=modes,methods=out),indent=2)+'\n')
if __name__=='__main__':
    if '--report' not in sys.argv:measure()
    report()
