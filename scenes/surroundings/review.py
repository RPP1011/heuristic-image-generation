"""Build an offline diagnostic from the original previews. No rendering or inference."""
import base64,html,json
from pathlib import Path
from build import packed

style="""
body{margin:0 auto;padding:20px;max-width:1100px;background:#f9f6ef;color:#173334;font:16px/1.5 system-ui}
h1{line-height:1.16}h2{font-size:1.1rem;margin:0 0 8px}header{position:sticky;top:0;background:#f9f6ef;z-index:1;padding:8px 0;border-bottom:1px solid #9eaea7}
select{font:inherit;padding:5px;border:1px solid;border-radius:4px;max-width:100%}
article{margin:22px 0;padding:15px;background:white;border-radius:8px}p{max-width:78ch}
figure{margin:0}figcaption{font-size:.9em}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.tile{position:relative;aspect-ratio:1;background-size:600% 100%;background-image:var(--img)}
b{position:absolute;outline:2px solid #ffdd63;box-shadow:0 0 0 3px #172e2b;pointer-events:none}
body.clean b{display:none}label{display:inline-block;margin:4px 12px 4px 0}a{color:#005357}
@media(max-width:750px){.grid{grid-template-columns:1fr 1fr}body{padding:8px}article{padding:10px}}
"""
script="""
const menus=[...document.querySelectorAll('select')];
function filter(){
 let n=0;
 for(const el of document.querySelectorAll('article')){
   el.hidden=menus.some(m=>m.value!=='all'&&el.dataset[m.id]!==m.value);
   if(!el.hidden)n++;
 }
 document.querySelector('output').textContent=n+' targets';
 document.body.classList.toggle('clean',!document.querySelector('input').checked)
}
document.addEventListener('change',filter);filter()
"""
def main():
    prompts=json.loads(Path('prompts.json').read_text())
    rows=json.loads(Path('subjects.json').read_text())['rows']
    with packed('archive') as ar:
        plans={r['key']:r['program'] for r in map(json.loads,ar.extractfile('traces.jsonl')) if r['method']=='directed'}
    output=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>Subject review</title><style>'+style+'</style><body><h1>Which subjects survive rendering?</h1>',
            '<p>One row per requested class and seed. Scores are detector confidences. A dash means no stored detection. A yellow outline marks the planned region in the three heuristic images. The reference has its own layout. Check visual evidence before treating a missed detection as a missing object.</p>',
            '<p>COCO photo adaptations under <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>. Open the corresponding prompt and seed in <a href="surface_study.html">the study</a> for source credits and full traces.</p>',
            '<header>']
    for key,label,opts in [
        ('status','Explicit',[('miss','Missed'),('hit','Detected'),('all','Any result')]),
        ('size','Plan',[('all','Any size'),('omitted','Absent'),('small','Below 5%'),('large','At least 5%')]),
        ('name','Subject',[('all','Any class')]+[(n,n) for n in sorted({r['name'] for r in rows})])]:
        output.append(f'<label>{label} <select id="{key}">'+''.join(f'<option value="{html.escape(v)}">{html.escape(t)}</option>' for v,t in opts)+'</select></label>')
    output.append('<label><input type=checkbox checked> Show plan</label><output></output></header><main>')
    with packed('previews') as ar:
        for m in ar:
            key=Path(m.name).stem
            img=base64.b64encode(ar.extractfile(m).read()).decode()
            output.append(f'<div style="--img:url(data:image/webp;base64,{img})">')
            for r in rows:
                if r['key']!=key:continue
                name=html.escape(r['name'])
                p=prompts[int(key[:2])]
                seed=p['seeds'][int(key[-1])]
                size='omitted' if not r['planned'] else 'small' if r['area']<.05 else 'large'
                status='hit' if r['directed']>=.5 else 'miss'
                boxes=[o['box'] for o in plans[key]['objects'] if o['name']==r['name']]
                marks=''.join(f'<b style="left:{x/10.24}%;top:{y/10.24}%;width:{w/10.24}%;height:{h/10.24}%"></b>' for x,y,w,h in boxes)
                plan=f"Largest box {r['area']:.1%}" if boxes else 'No planned box'
                output.append(f'<article data-name="{name}" data-size="{size}" data-status="{status}"><h2>{name} · Prompt {p["index"]+1} · Seed {seed} · {plan}</h2>{html.escape(p["text"])}<div class=grid>')
                for i,mode,label in [(0,'world','Previous'),(1,'finish','Textures'),(4,'directed','Explicit'),(5,'reference','SANA-Sprint')]:
                    score=f"{r[mode]:.2f}" if r[mode] else '–'
                    output.append(f'<figure><div class=tile style="background-position:{20*i}% 0">{marks if i!=5 else ""}</div><figcaption>{label} · {score}</figcaption></figure>')
                output.append('</div></article>')
            output.append('</div>')
    output.append('</main><script>'+script+'</script></body></html>')
    page='\n'.join(output)
    assert page.count('<article ')==len(rows)
    Path('subjects.html').write_text(page)
if __name__=='__main__':main()
