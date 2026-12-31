"""Create a local, label-hidden Weave vs SANA-Sprint ballot. No votes are bundled."""
import argparse,json,random,hashlib,zipfile
from pathlib import Path
from report import read,interval
import numpy as np
QUESTIONS=['Visual quality and coherence','Subject and attribute accuracy','Count, action and spatial relationships','Useful variation while following the prompt']
PAGE="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Paired review</title>
<style>
body{background:#f7f5ef;color:#1b3438;font:16px/1.45 system-ui;max-width:1350px;margin:auto;padding:2vw}
header,.buttons{display:flex;gap:10px;flex-wrap:wrap;align-items:center}header{justify-content:space-between}
h1,h2{font-size:22px}p{margin:.5em 0}button{background:white;color:inherit;padding:.5em 1em;border:1px solid #97ada2;border-radius:6px;font:inherit}
button[aria-pressed=true],#advance{background:#005753;color:white}button:disabled{opacity:.55}
#pairs{display:grid;grid-template-columns:1fr 1fr;gap:12px}img{width:50%;vertical-align:top;cursor:zoom-in}section{background:white;padding:8px}
fieldset{display:flex;align-items:center;justify-content:space-between;gap:5px;flex-wrap:wrap;border:0;border-bottom:1px solid #ced9d3;margin:0;padding:.55em 0}
dialog{max-width:95vw;border:0;background:#fff;padding:4px}dialog img{cursor:zoom-out;width:auto;max-width:92vw}
details{overflow-wrap:anywhere}small{font-size:14px} @media(max-width:700px){img{width:100%}button{padding:.32em .58em}}
</style>
<header><h1>Paired review</h1><span id=progress></span><div class=buttons><button id=back>Back</button><button id=save>Save ratings</button></div></header>
<p>Each side shows two seeds from one method. Select the stronger side on each criterion. Use Skip for an inapplicable criterion. Click any image to enlarge. Save ratings before leaving this page.</p>
<h2 id=prompt></h2><div id=pairs></div>
<div id=panel></div><p><button id=advance>Next</button></p>
<small id=info></small><details><summary>Credits</summary><div id=credits></div></details>
<dialog id=modal><img id=zoom alt="Enlarged sample"></dialog>
<script>
const data=PAYLOAD;
const el=k=>document.getElementById(k), votes={}, cases=data.cases;
let at=0;
function render(){
  const r=cases[at], choices=votes[r.i]??=Array(4).fill(null);
  el('progress').textContent=(at+1)+' / '+cases.length+' · '+data.res;
  el('prompt').textContent=r.prompt;
  el('pairs').replaceChildren();el('panel').replaceChildren();
  for(const side of ['A','B']){
    const section=document.createElement('section'),h=document.createElement('strong');
    h.textContent=side;section.append(h,document.createElement('br'));
    for(const src of r[side]){
      const img=new Image();img.alt='Option '+side;img.src=src;
      img.onclick=()=>{el('zoom').src=src;el('modal').showModal()};section.append(img);
    }
    el('pairs').append(section);
  }
  data.questions.forEach((q,j)=>{
    const f=document.createElement('fieldset'),buttons=document.createElement('div');
    f.textContent=q;f.setAttribute('aria-label',q);buttons.className='buttons';
    for(const v of ['A','Tie','B','Skip']){
      const b=document.createElement('button');b.textContent=v;b.setAttribute('aria-pressed',choices[j]===v);
      b.onclick=()=>{choices[j]=v;for(const z of buttons.children)z.setAttribute('aria-pressed',z===b);el('advance').disabled=choices.includes(null)};
      buttons.append(b)
    }
    f.append(buttons);el('panel').append(f);
  });
  el('back').disabled=!at;el('advance').disabled=choices.includes(null);
  el('advance').textContent=at+1<cases.length?'Next':'Save ratings';
}
el('back').onclick=()=>{if(at){at--;render()}};
el('advance').onclick=()=>{if(at+1===cases.length)el('save').click();else{at++;render();window.scrollTo(0,0)}};
el('save').onclick=()=>{
  const a=document.createElement('a');
  a.download='votes-'+data.seed+'.json';
  a.href=URL.createObjectURL(new Blob([JSON.stringify({seed:data.seed,res:data.res,votes})],{type:'application/json'}));
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
};
el('modal').onclick=()=>el('modal').close();
el('credits').textContent=data.credits;
el('info').textContent='Position changes by prompt. No ratings leave the browser. Images use adapted COCO and Quick, Draw! annotations and attributed photographs. See credits.';
render()</script></html>"""
def sides(seed):
    rng=random.Random(seed)
    # Balance A/B position within the two prompt strata.
    order=list(range(96))
    bits=[]
    for _ in range(2):
        subset=[True]*24+[False]*24
        rng.shuffle(subset)
        bits+=subset
    rng.shuffle(order)
    return order,bits
def make(seed,full):
    prompts=read('holdout')
    hashes=read('fresh_hashes')
    with zipfile.ZipFile('gallery.zip') as z:
        text=z.read('gallery.html').decode()
    data=json.JSONDecoder().raw_decode(text.split('const data=',1)[1])[0]
    broad=[r for r in data['rows'] if r['group']=='Broad test']
    assert len(broad)==96
    cases=[]
    order,bits=sides(seed)
    for i in order:
        row=broad[i]
        assert row['text']==prompts[i]['text']
        r={'i':i,'prompt':row['text']}
        for side,m,label in [('A' if bits[i] else 'B','weave','Weave'),('B' if bits[i] else 'A','reference','SANA-Sprint')]:
            r[side]=[]
            for j in range(2):
                k=f'{i:02d}-{j}'
                if full:
                    source=Path('fresh',m,k+'.png')
                    assert hashlib.sha256(source.read_bytes()).hexdigest()==hashes[m][k][0]
                    src=source.as_posix()
                else:src='data:image/webp;base64,'+row['pics'][j][row['labels'].index(label)][0]
                r[side].append(src)
        cases.append(r)
    refs=' · '.join((s['title'] or 'Untitled')+' — '+s['author']+' '+s['url']+' '+s['license'] for s in data['credits'])
    payload=dict(cases=cases,questions=QUESTIONS,seed=seed,res=1024 if full else 208,
        credits='COCO and Quick, Draw! CC BY 4.0. SANA-Sprint and Weave. Adapted photos BY 2.0 and BY-SA 2.0 as marked. '+refs)
    Path('review.html').write_text(PAGE.replace('PAYLOAD',json.dumps(payload).replace('<',r'\u003c')))
def tally(path):
    data=json.loads(path.read_text())
    order,bits=sides(data['seed'])
    assert set(data['votes']).issubset({str(i) for i in order})
    print('Resolution',data['res'],'review seed',data['seed'])
    for j,q in enumerate(QUESTIONS):
        values=[];ix=[]
        for i in order:
            v=data['votes'].get(str(i),[None]*4)[j]
            if v in [None,'Skip']:continue
            assert v in ['A','B','Tie']
            values.append(.5 if v=='Tie' else float((v=='A')==bits[i]))
            ix.append(i)
        if ix:print(q,len(ix),'of 96 rated, Weave share with ties split and 95% prompt interval',interval(values,np.array(ix),True))
        else:print(q,'unrated')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=740325)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--tally',type=Path)
    args=parser.parse_args()
    if args.tally:tally(args.tally)
    else:make(args.seed,args.full)
