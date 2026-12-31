"""Separate confirmation on held-out relation prompts, with paired prompt intervals."""
from confirm_run import methods,read,sha,save,Path
from report import interval
import numpy as np,json,sys,zipfile
def report():
    ps=read('confirm');rows=read('confirm_rows')
    scores={(r['method'],r['key']):r for r in read('confirm_scores')}
    stats={};data={}
    keys=[f'{i:02d}-{j}' for i in range(32) for j in range(2)]
    who=np.repeat(np.arange(32),2)
    actors=np.array([bool(set(ps[i]['nouns']) & {'person','man','woman','girl','boy'}) for i in who])
    for m in methods:
        d=data[m]={}
        r=[scores[m,k] for k in keys]
        for q,k in zip(r,keys):
            v=rows[m][k]
            assert v['seed']==ps[int(k[:2])]['seeds'][int(k[-1])]
        d['hits']=np.array([v['rank']==1 for v in r],int)
        d['order']=np.array([sum(v['pair_margins'])>0 for v in r],int)
        d['both']=np.array([min(v['pair_margins'])>0 for v in r],int)
        d['named']=np.array([max(v['noun_ranks'])==1 for v in r],int)
        d['aesthetic']=np.array([v['aesthetic'] for v in r])
        d['alignment']=np.array([v['align'] for v in r])
        d['diversity']=np.repeat([v['seed_distance'] for v in r[::2]],2)
        s=stats[m]={f:int(t.sum()) if t.dtype.kind=='i' else round(float(t.mean()),5) for f,t in d.items()}
        s.update(actors=int(actors.sum()),both_actors=int(d['both'][actors].sum()),named_actors=int(d['named'][actors].sum()),
                 routed=sum(bool(v.get('route')) for v in rows[m].values()),unique=len({v['sha'] for v in rows[m].values()}))
        print(m,s)
    pairs={a+'_minus_'+b:{f:interval(t-data[b][f],who,False,cut=16) for f,t in data[a].items()}
        for a,b in [('align','glaze'),('reflow','align'),('pair','align'),('pair','reflow'),('pair','reference'),('reflow','reference')]}
    save('follow',dict(methods=stats,paired=pairs))
def gallery():
    from PIL import Image,ImageDraw,ImageFont
    ps=read('confirm');rows=read('confirm_rows');font=ImageFont.truetype('DejaVuSans-Bold.ttf',16)
    with zipfile.ZipFile('confirm.zip','w') as z:
        for j in range(2):
            for i,p in enumerate(ps):
                if i%8==0:
                    out=Image.new('RGB',(1040,1860),'#f6f4ed');d=ImageDraw.Draw(out)
                    for x,title in enumerate(['Glaze','Align','Reflow','Pair','SANA-Sprint']):
                        d.text((12+x*207,6),title,font=font,fill='#143534')
                y=35+i%8*225;k=f'{i:02d}-{j}'
                d.text((12,y),k+'   '+p['text'],font=font,fill='#143534')
                for x,m in enumerate(methods):
                    f=Path('confirm/natural',m,k+'.png')
                    assert sha(f.read_bytes())==rows[m][k]['sha']
                    with Image.open(f) as im:out.paste(im.resize((192,192),Image.Resampling.LANCZOS),(10+x*207,y+25))
                if i%8==7:
                    f=f'confirm-{i//8}-{j}.jpg'
                    d.text((12,1834),'Fluent MIT · COCO and LVIS CC BY 4.0 · Adaptations CC BY-SA 2.0 · Credits in archive',font=font,fill='#143534')
                    out.save(f,quality=85)
                    z.writestr(zipfile.ZipInfo(f),Path(f).read_bytes())
        for f in ['sources.json','extra_sources.json','FLUENT-LICENSE.txt']:
            z.writestr(zipfile.ZipInfo(f),Path(f).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
if __name__=='__main__':
    report()
    if '--gallery' in sys.argv:gallery()
