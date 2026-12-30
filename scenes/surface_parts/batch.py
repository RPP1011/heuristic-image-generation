"""Generate GenEval trial images from the same browser implementation as the studio."""
import argparse
import base64
import io
import json
from pathlib import Path
import shutil
import time

from playwright.sync_api import sync_playwright
from PIL import Image

MODES=['coarse','predict','coded','scramble']
# Same development probes as the vector renderer.
DEV=['A blue bird','An elephant','A red bus','A bench','A giraffe','A dog',
     'A clock','A banana','A cat','A bicycle','An airplane','A bottle']


def setup(browser):
    page=browser.new_page(offline=True)
    for f in ['engine.js','surface.js']:
        page.add_script_tag(path=f if Path(f).exists() else '../vector/'+f)
    page.evaluate("""([bank,model])=>{
      window.bank=JSON.parse(bank); window.model=JSON.parse(model);
      window.engine=createEngine(window.bank);
      window.painter=surfaceRenderer(window.engine,window.bank,window.model);
    }""",[Path(f+'.json').read_text() for f in ('parts','textures')])
    return page


def draw(page,prompt,seed,mode):
    data,program,elapsed=page.evaluate("""async ([prompt,seed,mode])=>{
      const t=performance.now();
      const {canvas,program}=await painter.render(prompt,seed,mode);
      const ms=performance.now()-t;
      return [canvas.toDataURL().split(',')[1],program,ms]
    }""",[prompt,seed,mode])
    return base64.b64decode(data),program,elapsed


def preview(page):
    sheet=Image.new('RGB',(880,660))
    for i,p in enumerate(DEV):
        data,_,_=draw(page,p,602+i,'predict')
        pic=Image.open(io.BytesIO(data)).resize((220,220),Image.Resampling.LANCZOS)
        sheet.paste(pic,(220*(i%4),220*(i//4)))
    sheet.save('dev.jpg',quality=92)


def batch(page,run):
    mode={'repeat':'predict','full_coded':'coded'}.get(run,run)
    start=time.perf_counter()
    rows=[]
    for i,line in enumerate(Path('ge.jsonl').read_text().splitlines()):
        obj=json.loads(line)
        if run not in ('predict','full_coded') and obj['tag']!='single_object':
            continue
        folder=Path('runs')/run/f'{i:05d}'
        (folder/'samples').mkdir(parents=True,exist_ok=True)
        (folder/'metadata.jsonl').write_text(line+'\n')
        for j in (range(1,4) if run=='repeat' else [0]):
            seed=40931+4*i+j
            data,prog,ms=draw(page,obj['prompt'],seed,mode)
            (folder/'samples'/f'{j:05d}.png').write_bytes(data)
            rows.append(dict(i=i,seed=seed,ms=ms,program=prog))
        if i%40==0:
            print(run,i,time.perf_counter()-start,flush=True)
    Path(run+'_draws.json').write_text(json.dumps(rows)+'\n')
    print('done',run,len(rows),time.perf_counter()-start,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+',choices=MODES+['repeat','dev','full_coded'])
    args=parser.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(browser)
        for name in args.runs:
            if name=='dev':
                preview(page)
            else:
                batch(page,name)
        browser.close()


if __name__=='__main__':
    main()
