"""Post hoc source retrieval. Never imported by the generator."""
from pathlib import Path
import json,sys,hashlib,zipfile
from build import packed
import numpy as np
from PIL import Image,ImageDraw,ImageOps
METHODS=['fusion','natural','grain','wash','inlay','reference']

def photos(records):
    ids={s['instance'] for s in records}
    with zipfile.ZipFile('anno.zip') as z:
        ann={a['id']:a for a in json.load(z.open('annotations/instances_train2017.json'))['annotations'] if a['id'] in ids}
    for s in records:
        a=ann[s['instance']]
        fp=Path('cache')/('%012d.jpg'%s['image'])
        if not fp.exists():
            from urllib.request import urlretrieve
            fp.parent.mkdir(exist_ok=True)
            urlretrieve('https://s3.us-east-1.amazonaws.com/images.cocodataset.org/train2017/'+fp.name,fp)
        assert hashlib.sha256(fp.read_bytes()).hexdigest()==s['sha256']
        image=Image.open(fp).convert('RGB')
        mask=Image.new('L',image.size,0)
        for poly in a['segmentation']:ImageDraw.Draw(mask).polygon(poly,fill=255)
        obj=Image.new('RGB',image.size,'white')
        obj.paste(image,mask=mask)
        obj=ImageOps.contain(obj.crop(mask.getbbox()),(340,340))
        canvas=Image.new('RGB',(512,512),'white')
        canvas.paste(obj,((512-obj.width)//2,(512-obj.height)//2))
        yield canvas
        yield ImageOps.mirror(canvas)

def measure():
    import torch,open_clip
    from score import halves
    ps=json.loads(Path('prompts.json').read_text())
    bank=json.loads(Path('../fusion/sources.json').read_text())
    with packed('archive') as f:
        programs={r['key']:r['program'] for r in map(json.loads,f.extractfile('traces.jsonl')) if r['method']=='inlay'}
        hashes={k:h for h,k in (l.decode().split() for l in f.extractfile('hashes.txt'))}
    records=[s for views in bank.values() for v in views for s in v['sources']]
    source_ids=[s['image'] for s in records]
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    @torch.inference_mode()
    def features(inputs):
        out=[];batch=[]
        def flush():
            out.extend(model.encode_image(torch.stack(batch).cuda(),normalize=True).cpu().numpy())
            batch.clear()
        for pic in inputs:
            batch.append(prep(pic))
            if len(batch)==32:flush()
        if batch:flush()
        return np.asarray(out)
    gallery=features(photos(records))
    def panels(m):
        for p in ps[:48]:
            for j in (0,1):
                path=f"{m}/{p['index']:02d}-{j}.png"
                fp=Path('out')/path
                assert hashlib.sha256(fp.read_bytes()).hexdigest()==hashes[path]
                yield from halves(Image.open(fp).convert('RGB'),p['axis'])
    labels=[p[k] for p in ps[:48:2] for k in ('a','b')]
    with torch.inference_mode():
        token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
        nouns=model.encode_text(token(['a picture of a '+k for k in labels]).cuda(),normalize=True).cpu().numpy()
    data=[]
    for m in METHODS:
        reps=features(panels(m))
        prediction=(reps@nouns.T).reshape(48,2,2,48).argmax(-1)
        scores=(reps@gallery.T).reshape(48,2,2,-1,2).max(4)
        for i,p in enumerate(ps[:48]):
            for j in (0,1):
                key=f"{i:02d}-{j}"
                for z,o in enumerate(programs[key]['objects']):
                    label=o['category']
                    if len(bank[label])!=2:continue
                    side=z if p['sign']<0 else 1-z
                    sims=scores[i,j,side]
                    used=[s['image'] for s in o['photo']['sources']]
                    other=[s['image'] for v in bank[label] for s in v['sources'] if s['image'] not in used]
                    assert len(used)==len(other)==3
                    a,b=[max(sims[source_ids.index(x)] for x in group) for group in [used,other]]
                    data.append(dict(method=m,key=key,noun=label,prediction=labels[prediction[i,j,side]],side=side,nearest=source_ids[int(sims.argmax())],
                        contributor=bool(source_ids[int(sims.argmax())] in used),
                        similarity=float(sims.max()),own=float(a),alternate=float(b)))
    Path('attribution.json').write_text(json.dumps(data,separators=(',',':'))+'\n')

def report():
    rows=json.loads(Path('attribution.json').read_text())
    with packed('archive') as f:
        exact={(s['method'],s['key']):s['exact'] for s in json.load(f.extractfile('scores.json')) if 'exact' in s}
    for m in METHODS:
        values=[r for r in rows if r['method']==m]
        correct=np.array([r['prediction']==r['noun'] for r in values])
        assert len(values)==192
        assert all(exact[m,v['key']]==both for v,both in zip(values[::2],correct.reshape(-1,2).all(1)))
        print(m,'correct panels',int(correct.sum()),'nouns with 4/4',
              sum(all(r['prediction']==n for r in values if r['noun']==n) for n in set(r['noun'] for r in values)))
        diff=np.array([r['own']-r['alternate'] for r in values])
        print(m,len(values),'within noun',int(sum(diff>0)),'global',sum(r['contributor'] for r in values),
              'mean margin',round(diff.mean(),4),'nearest cosine p50/max',
              np.round(np.percentile([r['similarity'] for r in values],[50,100]),4))
if __name__=='__main__':
    if '--measure' in sys.argv:measure()
    report()
