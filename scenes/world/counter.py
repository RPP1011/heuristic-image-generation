"""Separate the illumination words from the content planner. No candidate selection."""
from pathlib import Path
import io,sys,shutil,json,hashlib,subprocess
from analyze import summary
import numpy as np

root=Path('interventions')
def render():
    from playwright.sync_api import sync_playwright
    from sample import generate
    from PIL import Image,ImageDraw,ImageFont
    prompts=json.loads(Path('prompts.json').read_text())
    modes=['stage','world']
    for m in modes:(root/'out'/m).mkdir(exist_ok=True,parents=True)
    # Display all four sky controls for the first five subjects, seed one.
    sheet=Image.new('RGB',(1344,1916),'#f7f6f2')
    g=ImageDraw.Draw(sheet)
    def label(x,y,text,n,bold=False):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
        g.text((x,y),text,font=font,fill='#173334')
    label(24,20,'One scene under four lighting conditions',29,True)
    label(24,61,'Identical scene program and seed in each row   /   Non-neural 1024 px outputs',19)
    skies=['day','cloud','dusk','night']
    for i,s in enumerate(['Daylight','Overcast','Sunset','Night']):label(24+i*326,109,s,19,True)
    credits={}
    with sync_playwright() as pw,(root/'traces.jsonl').open('w') as log:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('world_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        page.evaluate('db.prompts=[]')
        for i in range(0,32,2):
            p=prompts[i]
            text=p['text'].rsplit(' in bright daylight',1)[0].rsplit(' under an overcast sky',1)[0]+'.'
            pair=['day','night'] if i%4==0 else ['cloud','dusk']
            for j,seed in enumerate(p['seeds']):
                original=None
                for m in modes:
                    display=m=='world' and i<10 and not j
                    for sky in (skies if display else pair):
                        page.evaluate("s=>document.getElementById('weather').value=s",sky)
                        data,q,_=generate(page,text,seed,m)
                        plan=q['plan'];env=plan.pop('world')
                        assert env['time']==sky
                        if original is not None:assert plan==original and env['raster']==fp
                        else:original=plan;fp=env['raster']
                        if display:
                            y=145+346*(i//2)
                            if sky=='day':
                                label(24,y,text,17)
                                credits[str(i)]=dict(text=text,seed=seed,sources=q['sources'])
                            with Image.open(io.BytesIO(data)) as im:
                                sheet.paste(im.convert('RGB').resize((313,313),Image.Resampling.LANCZOS),
                                            (24+326*skies.index(sky),y+25))
                        if sky not in pair:continue
                        k=f'{i+pair.index(sky):02d}-{j}'
                        (root/'out'/m/(k+'.png')).write_bytes(data)
                        print(json.dumps(dict(method=m,key=k,sky=sky,text=text,seed=seed,raster=fp,
                              sha256=hashlib.sha256(data).hexdigest())),file=log)
            print(i,flush=True)
        b.close()
    label(24,1880,'COCO image adaptations · CC BY-SA 4.0 · Attributions in light_sources.json',16)
    sheet.save('lighting.jpg',quality=91)
    Path('light_sources.json').write_text(json.dumps(credits,indent=2)+'\n')
    shutil.copy('prompts.json',root/'prompts.json')
    ref=root/'out'/'reference'
    if not ref.exists():ref.symlink_to('../../out/reference',target_is_directory=True)

def score():
    subprocess.run([str(Path('sprint/bin/python').absolute()),'../../relations/score.py'],cwd=root,check=True)
    rows={(r['method'],r['key']):r for r in json.loads((root/'scores.json').read_text())}
    assert len(rows)==320
    traces=list(map(json.loads,(root/'traces.jsonl').read_text().splitlines()))
    for t in traces:
        m,k=t['method'],t['key']
        assert hashlib.sha256((root/'out'/m/(k+'.png')).read_bytes()).hexdigest()==t['sha256']
        r=rows[m,k]
        for name in ['rank','margin','align','aesthetic']:t[name]=r[name]
    Path('interventions.json').write_text(json.dumps(traces,indent=1)+'\n')

def audit():
    rows={(r['method'],r['key']):r for r in json.loads(Path('interventions.json').read_text())}
    assert len(rows)==128
    for a in range(0,32,2):
        for j in (0,1):
            group=[rows[m,f'{i:02d}-{j}'] for m in ['stage','world'] for i in [a,a+1]]
            for k in ['raster','seed','text']:assert len({r[k] for r in group})==1
    out={};hits={}
    for m in ['stage','world']:
        ordered=[r for (name,k),r in sorted(rows.items()) if name==m]
        v=np.array([r['margin'] for r in ordered]).reshape(16,2,2)
        hit=(v>0)+.5*(v==0)
        hits[m]=hit.mean((1,2))
        out[m]=dict(top1=sum(r['rank']==1 for r in ordered),choice=summary(hits[m]),
            both=int(np.all(v>0,axis=1).sum()),day_night=float(hit[::2].mean()),cloud_dusk=float(hit[1::2].mean()))
    out['world_minus_stage']=summary(hits['world']-hits['stage'])
    print(out)
    Path('intervention_report.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if '--render' in sys.argv:render()
    elif '--score' in sys.argv:score()
    else:audit()
