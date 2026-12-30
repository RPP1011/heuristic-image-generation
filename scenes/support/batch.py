"""Render from text and seed alone. Keep image-based evaluation in other processes."""
import json
from pathlib import Path
import base64
from time import perf_counter
from playwright.sync_api import sync_playwright
import shutil
import psutil

MODES=['camera','boxes','snap','contact']

def source(name):
    for folder in ['.','../camera','../structure','../glyphs','../interact','../views','../grounding','../quilt','../forms','../settings','../articulation','../relations','../surface_parts','../vector','..']:
        path=Path(folder)/name
        if path.exists():return path
    raise FileNotFoundError(name)

def setup(browser):
    page=browser.new_page(offline=True)
    for f in ('engine.js','planner.js','compose.js','control.js','figure.js','environment.js','forms.js','quilt.js','ground.js','views.js','interact.js','glyphs.js','structure.js','camera.js','support.js'):
        page.add_script_tag(path=str(source(f)))
    page.evaluate("""([parts,model,atlas,world,evidence,views,motions,glyphs,structures,framing,supports])=>{
      window.engine=createEngine(parts);
      window.solver=planner(model,engine);
      window.rig=poseControl(atlas,solver);
      window.land=environment(world);
      window.runner=supportModel({supports,framing,motions,evidence,views,glyphs,structures},engine,solver,rig,land)
    }""",[json.loads(source(f+'.json').read_text()) for f in ('parts','model','atlas','world','evidence','views','motions','glyphs','atlas_parts','framing','supports')])
    return page

JS="""async ([text,seed,mode])=>{
  const t=performance.now();
  const program=runner.run(text,seed,mode);
  const canvas=await runner.draw(program);
  const ms=performance.now()-t;
  const base64=canvas.toDataURL().split(',')[1];
  return {program,ms,png_ms:performance.now()-t,base64}
}"""

def sample(page,text,seed,mode,path):
    t=perf_counter()
    row=page.evaluate(JS,[text,seed,mode])
    if 'base64' in row:
        data=base64.b64decode(row.pop('base64'))
        row['transfer_ms']=(perf_counter()-t)*1000
        path.write_bytes(data)
    return row


def memory():
    p=psutil.Process()
    total=0
    for q in [p]+p.children(recursive=True):
        try:total+=q.memory_info().rss
        except psutil.NoSuchProcess:pass
    return total


def main(folder='.'):
    t=perf_counter()
    rows=json.loads((Path(folder)/'prompts.json').read_text())
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b)
        print('setup',perf_counter()-t,flush=True)
        with open(Path(folder)/'traces.jsonl','w') as log:
            for m in (MODES if folder=='.' else ['camera','contact']):
                dest=Path(folder)/'out'/m
                dest.mkdir(parents=True,exist_ok=True)
                for p in rows:
                    for j,seed in enumerate(p['seeds']):
                        key=f"{p['index']:02d}-{j}"
                        row=sample(page,p['text'],seed,m,dest/(key+'.png'))
                        print(json.dumps(dict(method=m,key=key,seed=seed,rss=memory(),**row)),file=log,flush=True)
                    if p['index']%16==0:print(m,key,perf_counter()-t,flush=True)
                print('finished',m,perf_counter()-t,flush=True)
        b.close()


if __name__=='__main__':
    import sys
    main('observed' if '--observed' in sys.argv else '.')
