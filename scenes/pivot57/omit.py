"""Inspect the effect of a single word with the seed held fixed, including actual final pixels."""
from pivot import *
from plan import STOP
from concurrent.futures import ProcessPoolExecutor
import argparse,html

@lru_cache(1)
def assets():return model(),Atlas(),Wardrobe(),Places()

def one(text,seed,engine):
    db,atlas,W,places=assets()
    p,pic=program(db,atlas,W,text,seed,engine,places)
    rgb=generate(atlas,W,p,pic,places)
    # Separate a change of program from a change of pixels. Exclude parser bookkeeping.
    keys=['kind','view','person','suit','tone','rect','donors','share','flip_surface','reflect','x','y','extent','turn','mirror']
    parts=dict(subjects=[v['kind'] for v in p['layers']],
        foreground=[p.get('flip'),[[v.get(k) for k in keys] for v in p['layers']]],
        setting=[p['setting'],p['night']],photos=[p.get('context',{}).get(k) for k in ('images','flip')])
    return rgb,parts

def thumb(a):
    ok,raw=cv.imencode('.webp',resize(a,310),[cv.IMWRITE_WEBP_QUALITY,84])
    assert ok
    return '<img alt="Rendered preview" src="data:image/webp;base64,'+base64.b64encode(raw).decode()+'">'

def inspect(text,seed,engine,show=False):
    rgb,parts=one(text,seed,engine)
    digest=sha(encode(rgb))
    words=[]
    if show:
        cards=['<article>'+thumb(rgb)+'<h2>Original</h2><p>'+html.escape(text)+'</p></article>']
    for match in re.finditer('[A-Za-z0-9]+',text):
        token=match[0]
        if token.lower() in STOP or len(token)<2:continue
        query=text[:match.start()]+'zzqxzz'+text[match.end():]
        revised,p=one(query,seed,engine)
        delta=cv.absdiff(rgb,revised)
        different=float(np.mean(delta.max(2)>12))
        changed=[k for k,v in parts.items() if p[k]!=v]
        record=dict(word=token,start=match.start(),identical=not bool(delta.any()),
                    changed=changed,area=round(different,6),mae=round(float(delta.mean()),6))
        words.append(record)
        if show:
            desc='Pixel identical' if record['identical'] else f"{different:.1%} changed"
            cards.append('<article>'+thumb(revised)+'<h2>Mask “'+html.escape(token)+'”</h2><p>'+desc+(' · '+', '.join(changed) if changed else '')+'</p></article>')
    result=dict(seed=seed,sha=digest,words=words,subjects=parts['subjects'])
    if show:
        body="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Word effects</title><style>body{background:#f6f4ed;color:#153b3b;font:16px/1.5 system-ui;margin:3vw}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));gap:18px}
article{background:white;padding:12px}article:first-child{background:#154444;color:white}img{width:100%}
h2{margin:4px 0;font-size:17px}p{margin:4px 0}details{overflow-wrap:anywhere}</style>
<h1>Which words change the image?</h1>
<p>Each preview replaces one word with an unknown token and keeps the seed fixed. The percentage counts full-resolution pixels where any channel changed by more than 12 on a scale of 255. A change can be unrelated to the word's meaning.</p><main>"""
        credits='COCO CC BY 4.0. Adapted photography CC BY-SA 2.0. Images cropped, masked, recolored, warped and combined. '+json.dumps(read('sources')+read('wardrobe'),ensure_ascii=False)
        doc=body+''.join(cards)+'</main><details><summary>Sources and credits</summary>'+html.escape(credits)+'</details></html>'
        Path('words.html').write_text(doc)
    return result

def run(args):
    i,p=args
    return {f'{i:02d}-{j}':inspect(p['text'],seed,'wash') for j,seed in enumerate(p['seeds'])}

def summary(rows):
    trace=read('fresh_wash')
    assert set(rows)==set(trace)
    output={}
    for corpus,lo,hi in [('parti',0,48),('coco',48,96)]:
        items=[r for k,r in rows.items() if lo<=int(k[:2])<hi]
        for k,r in rows.items():assert trace[k]['sha']==r['sha']
        words=[w for r in items for w in r['words']]
        output[corpus]=dict(tests=len(words),unchanged=sum(w['identical'] for w in words),
            large=sum(w['area']>=.1 for w in words),
            photos_only=sum(w['changed']==['photos'] for w in words),
            foreground=sum('foreground' in w['changed'] for w in words),
            empty=sum(not r['subjects'] for r in items))
        assert all(w['identical'] or w['changed'] for w in words)
    return output

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('text',nargs='?')
    ap.add_argument('--seed',type=int,default=874)
    ap.add_argument('--engine',choices=['pivot','wash'],default='wash')
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--batch',action='store_true')
    opt=ap.parse_args()
    if opt.batch:
        rows={}
        with ProcessPoolExecutor(opt.jobs) as pool:
            for j,v in enumerate(pool.map(run,enumerate(read('holdout')))):
                rows.update(v)
                if j%10==0:print(j,flush=True)
        save('effects',rows)
        print('MASKED')
    elif opt.text:
        print(json.dumps(inspect(opt.text,opt.seed,opt.engine,True),indent=2))
    else:print(summary(read('effects')))
