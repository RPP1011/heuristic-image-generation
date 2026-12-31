"""Assign paired original and swapped images jointly to their two prompts."""
from plan import read,save,sha
from pathlib import Path
import numpy as np,json,sys

def score():
    import torch,open_clip
    from PIL import Image
    ps=read('swap/holdout');assert len(ps)==36
    hh=read('swap/hashes')
    refs=list(map(json.loads,Path('swap/reference.jsonl').read_text().splitlines()))
    assert len(refs)==2*len(ps)
    base=read('confirm_hashes')
    hh['reference']={}
    for p in ps:
        for j,seed in enumerate(p['seeds']):
            i=p['index'];r=refs[2*i+j];assert r['index']==i and r['seed']==seed
            hh['reference'][f'{i:02d}-{j}']=[base['reference'][f"{p['original']:02d}-{j}"][0],r['sha']]
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    tok=open_clip.get_tokenizer('ViT-B-32-quickgelu')
    records=[]
    with torch.inference_mode():
        txt=model.encode_text(tok([p[k] for p in ps for k in ('before','text')]).cuda(),normalize=True).cpu().numpy()
        for method,items in hh.items():
            for key,digests in items.items():
                i,j=map(int,key.split('-'))
                p=ps[i];orig=f"{p['original']:02d}-{j}.png"
                a=Path('swap/partition/'+key+'a.png') if method=='partition' else Path('confirm',method,orig)
                b=Path('swap','fresh/reference' if method=='reference' else method,key+'.png')
                ims=[]
                for f,d in zip((a,b),digests):
                    assert sha(f.read_bytes())==d
                    with Image.open(f) as im:
                        assert im.size==(1024,1024)
                        ims.append(prep(im.convert('RGB')))
                x=model.encode_image(torch.stack(ims).cuda(),normalize=True).cpu().numpy()
                cos=x@txt[2*i:2*i+2].T
                margin=float((cos[0,0]-cos[0,1])+(cos[1,1]-cos[1,0]))
                records.append(dict(method=method,key=key,group=p['group'],id=i,hashes=digests,cosine=cos.tolist(),margin=margin))
    save('binding_rows',dict(prompts=ps,rows=records))
def report():
    from report import interval
    raw=read('binding_rows');rows=raw['rows'];ps=raw['prompts']
    out={}
    for g in ['color','texture','all']:
        scores={};res=out[g]={}
        for m in ['atlas','partition','infill','reference']:
            rr=sorted([q for q in rows if q['method']==m and (g=='all' or q['group']==g)],key=lambda r:r['key'])
            ids=np.array([r['id'] for r in rr])
            v=np.array([r['margin'] for r in rr])
            win=(v>1e-6).sum();tie=(abs(v)<=1e-6).sum()
            scores[m]=(v>1e-6)+.5*(abs(v)<=1e-6)
            changed=sum(q['hashes'][0]!=q['hashes'][1] for q in rr)
            res[m]=dict(n=len(v),different=changed,win=int(win),ties=int(tie),assignment=float(scores[m].mean()))
        assert res['atlas']['different']==0 and res['atlas']['ties']==res['atlas']['n']
        for m in ('partition','infill','reference'):
            res[m+'_minus_atlas']=interval(scores[m]-scores['atlas'],ids)
    save('binding',out)
    print(out['all'])
if __name__=='__main__':
    if '--report' not in sys.argv:score()
    report()
