"""Make a model-blind full-resolution ballot and score one completed ballot offline."""
from pathlib import Path
import json,random,hashlib,argparse
from analyze import summary as ci
import numpy as np
from build import packed

HTML="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Paired review</title>
<style>
body{background:#faf9f6;color:#133d39;font:16px/1.5 system-ui;margin:auto;padding:20px;max-width:1440px}
h1{font-size:22px}button{font:inherit;color:inherit;border:1px solid #abc4bb;background:white;border-radius:6px;padding:6px 12px;cursor:pointer}button[aria-pressed=true]{color:white;background:#13564d}button:disabled{opacity:.45}
#grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}img{width:100%;display:block;cursor:zoom-in;max-height:58vh;object-fit:contain}
dialog{max-width:95vw;padding:6px;border:0}dialog img{width:1024px;max-height:none;cursor:zoom-out}
nav,.question{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:10px}
span{flex:1}strong{display:block;text-align:center}
</style>
<nav><button id="prev">Previous</button><span id="count"></span><button id="next">Next</button><button id="save">Export votes</button></nav>
<h1 id="prompt"></h1>
<div id="grid"><div><strong>Left</strong><img alt="Left image" id="l"></div><div><strong>Right</strong><img alt="Right image" id="r"></div></div>
<small>Open either image for the full 1024 px view. Select a winner for each question. Use Tie if equal. Votes stay in this tab until exported.</small>
<div id="controls"></div><dialog id="zoom"><img alt="Full resolution" id="detail"></dialog>
<script>
const items=__CASES__,votes=items.map(()=>[null,null]),el=k=>document.getElementById(k);
let pos=0;
for(const id of ['l','r'])el(id).onclick=()=>{el('detail').src=el(id).src;el('zoom').showModal()};
el('zoom').onclick=()=>el('zoom').close();
function show(){
  const item=items[pos];el('prompt').textContent=item.text;
  el('l').src=item.left;el('r').src=item.right;
  el('count').textContent=(pos+1)+' of '+items.length+' · '+votes.filter(v=>v.every(x=>x!==null)).length+' complete';
  el('prev').disabled=!pos;el('next').disabled=pos+1===items.length;
  el('controls').replaceChildren();
  for(const [i,q] of ['Which image has better visual quality and fewer artifacts?','Which image follows the prompt more closely, including objects, attributes and layout?'].entries()){
    const d=document.createElement('div'),s=document.createElement('span');d.className='question';s.textContent=q;d.append(s);
    for(const a of ['Left','Tie','Right']){
      const b=document.createElement('button');b.textContent=a;b.setAttribute('aria-pressed',votes[pos][i]===a);
      b.onclick=()=>{votes[pos][i]=a;show()};d.append(b)
    }
    el('controls').append(d);
  }
}
el('prev').onclick=()=>{pos--;show()};el('next').onclick=()=>{pos++;show()};
el('save').onclick=()=>{
 const data=items.map((v,i)=>({id:v.id,votes:votes[i]})),a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));a.download='votes.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)
};show();
</script></html>"""

def make(folder,seed):
    rng=random.Random(seed)
    prompts=json.loads(Path('prompts.json').read_text())
    with packed('archive') as f:
        hashes={k:v for v,k in (r.decode().split() for r in f.extractfile('hashes.txt'))}
    order=list(range(192));rng.shuffle(order)
    if folder.with_suffix('.key.json').exists():raise FileExistsError('Key already exists')
    folder.mkdir(parents=True,exist_ok=False)
    items=[];key={}
    for ix in order:
        i,j=divmod(ix,2)
        left=rng.choice(['Left','Right'])
        uid='%024x'%rng.getrandbits(96)
        item=dict(id=uid,text=prompts[i]['text'])
        for side in ['Left','Right']:
            method='actors' if side==left else 'reference'
            k=f'{method}/{i:02d}-{j}.png'
            data=(Path('out')/k).read_bytes()
            if hashlib.sha256(data).hexdigest()!=hashes[k]:raise ValueError('PNG mismatch for '+k)
            path=uid+'_'+side+'.png'
            (folder/path).write_bytes(data)
            item[side.lower()]=path
        items.append(item)
        key[uid]=dict(index=i,draw=j,actors=left)
    (folder/'index.html').write_text(HTML.replace('__CASES__',json.dumps(items).replace('<',r'\u003c')))
    folder.with_suffix('.key.json').write_text(json.dumps(key))
    print('Keep the key separate from the review folder.')

def score(folder,path):
    key=json.loads(folder.with_suffix('.key.json').read_text())
    rows=json.loads(path.read_text())
    if len(rows)!=192 or set(key)!={r['id'] for r in rows}:raise ValueError('Incorrect ballot')
    x=np.zeros((96,2,2))
    for row in rows:
        if len(row['votes'])!=2 or not all(v in ('Left','Right','Tie') for v in row['votes']):
            raise ValueError('Incomplete ballot')
        r=key[row['id']]
        x[r['index'],r['draw']]=[.5 if v=='Tie' else float(v==r['actors']) for v in row['votes']]
    result={}
    for name,group in [('seating',x[:16]),('riding',x[16:32]),('boards',x[32:48]),('handheld',x[48:64]),('random',x[64:80]),('open',x[80:])]:
        result[name]={}
        for i,q in enumerate(['visual','adherence']):
            a=group[:,:,i]
            result[name][q]=dict(actors=int((a==1).sum()),tie=int((a==.5).sum()),reference=int((a==0).sum()),share=ci(a.mean(1)))
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--seed',type=int,default=294731)
    parser.add_argument('--score',type=Path)
    args=parser.parse_args()
    if args.score:score(args.folder,args.score)
    else:make(args.folder,args.seed)
