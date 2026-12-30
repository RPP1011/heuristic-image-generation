"""Render from text and seed alone. Keep image-based evaluation in other processes."""
import json
from pathlib import Path
import base64
from time import perf_counter
from playwright.sync_api import sync_playwright
import shutil
import psutil

MODES=['plan','rules','learned','flat','legacy']


def source(filename):
    direct=Path(filename)
    if direct.exists():return direct
    if filename=='surface.js':return Path('../surface_parts/surface.js')
    if filename=='phrases.json':return Path('../phrases.json')
    return Path('../vector')/filename


def setup(browser):
    page=browser.new_page(offline=True)
    for f in ('engine.js','surface.js','ground.js','planner.js','compose.js'):
        page.add_script_tag(path=str(source(f)))
    page.evaluate("""([parts,tex,model,lex])=>{
      window.engine=createEngine(parts);
      window.painter=surfaceRenderer(engine,parts,tex);
      window.words=lex.phrases;
      window.solver=planner(model,engine);
      window.makeImage=compositor(painter)
    }""",[json.loads(source(f+'.json').read_text()) for f in ('parts','textures','model','phrases')])
    return page


JS="""async ([text,seed,mode])=>{
  const t=performance.now();
  let canvas,program;
  if(mode==='legacy'){
    let input=text;
    try{engine.parse(text)}catch{
      const projected=suggest(text,engine,words);
      if(!projected)return {error:'Unsupported'};
      input=projected.prompt;
    }
    const output=await painter.render(input,seed,'coded');
    canvas=output.canvas;
    program={objects:output.program,input};
  }else{
    let graph;
    try{graph=solver.parse(text)}catch(e){
      if(!e.message.startsWith('No recognized'))throw e;
      return {error:e.message};
    }
    program=solver.compose(graph,seed,mode);
    canvas=await makeImage(program);
  }
  const ms=performance.now()-t;
  return {program,ms,base64:canvas.toDataURL().split(',')[1]}
}"""


def sample(page,text,seed,mode,path):
    row=page.evaluate(JS,[text,seed,mode])
    if 'base64' in row:
        path.write_bytes(base64.b64decode(row.pop('base64')))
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
