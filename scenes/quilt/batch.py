"""Render from text and seed alone. Keep image-based evaluation in other processes."""
import json
from pathlib import Path
import base64
from time import perf_counter
from playwright.sync_api import sync_playwright
import shutil
import psutil

MODES=['foreign','nearest','average','scale','photo','mean','strips','quilt']

def source(name):
    for folder in ['.','../forms','../settings','../articulation','../relations','../surface_parts','../vector','..']:
        path=Path(folder)/name
        if path.exists():return path
    raise FileNotFoundError(name)

def setup(browser,reference=False):
    page=browser.new_page(offline=True)
    for f in ('engine.js','planner.js','compose.js','control.js','figure.js','environment.js','forms.js','quilt.js'):
        page.add_script_tag(path=str(source(f)))
    page.evaluate("""([parts,model,atlas,world,bank,palettes,photos])=>{
      window.engine=createEngine(parts);
      window.solver=planner(model,engine);
      window.rig=poseControl(atlas,solver);
      window.land=environment(world);
      window.forms=quiltRenderer(bank,palettes,engine.colors,photos);
      window.makeImage=compositor(null,figure,land.paint,forms.layer)
    }""",[json.loads(source(f+'.json').read_text()) for f in ('parts','model','atlas','world','outlines','registered')]+[json.loads(Path('shapes.json').read_text()) if reference else None])
    return page

JS="""async ([text,seed,mode])=>{
  const t=performance.now();
  let graph;
  try{graph=solver.parse(text)}catch(e){
    if(!e.message.startsWith('No recognized'))throw e;
    graph=null;
  }
  const program=graph?rig.compose(graph,text,seed,'contact'):{objects:[],links:[],seed,ignored:[text]};
  program.setting=land.infer(text,seed,'scene');
  forms.apply(program,mode);
  const canvas=await makeImage(program);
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


def main():
    t=perf_counter()
    rows=json.loads(Path('prompts.json').read_text())
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b)
        print('setup',perf_counter()-t,flush=True)
        with open('traces.jsonl','w') as log:
            for m in MODES:
                if m=='photo':
                    page.close()
                    page=setup(b,reference=True)
                folder=Path('out')/m
                folder.mkdir(parents=True,exist_ok=True)
                for p in rows:
                    for j,seed in enumerate(p['seeds']):
                        key=f"{p['index']:02d}-{j}"
                        row=sample(page,p['text'],seed,m,folder/(key+'.png'))
                        print(json.dumps(dict(method=m,key=key,seed=seed,rss=memory(),**row)),file=log,flush=True)
                    if p['index']%16==0:print(m,key,perf_counter()-t,flush=True)
                print('finished',m,perf_counter()-t,flush=True)
        b.close()


if __name__=='__main__':
    main()
