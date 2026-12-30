"""Rasterize the same SVG used by the offline generator. No input photos."""
import argparse
import base64
import json
from pathlib import Path
import shutil
import time

from playwright.sync_api import sync_playwright

DEVELOPMENT = ['A blue bird', 'An elephant', 'A red bus', 'A bench', 'A giraffe', 'A dog',
               'A clock', 'A banana', 'A cat', 'A bicycle', 'An airplane', 'A bottle']
JS = """async ([prompt, seed, blind, clear, size]) => {
 const start=performance.now(), {svg,program}=engine.compose(prompt,seed,{blind,clear});
 const url=URL.createObjectURL(new Blob([svg],{type:'image/svg+xml'}));
 const img=new Image();
 img.src=url;
 await img.decode();
 const canvas=document.createElement('canvas');canvas.width=size;canvas.height=size;
 canvas.getContext('2d').drawImage(img,0,0,size,size);
 URL.revokeObjectURL(url);
 const ms=performance.now()-start;
 return [canvas.toDataURL().split(',')[1],program,ms];
}"""


def setup(browser):
    page = browser.new_page()
    page.add_script_tag(path='engine.js')
    page.evaluate('s=>window.engine=createEngine(JSON.parse(s))',Path('parts.json').read_text())
    return page


def draw(page, prompt, seed, blind=False, clear=False, size=1024):
    data, program, ms = page.evaluate(JS,[prompt, seed, blind, clear, size])
    return base64.b64decode(data), program, ms


def main():
    import io
    from PIL import Image
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',choices=['dev','single','shape','all'],default='dev')
    args=parser.parse_args()
    folder=Path('runs')/args.run
    folder.mkdir(exist_ok=True,parents=True)
    rows=[]
    start=time.perf_counter()
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b)
        if args.run=='dev':
            sheet=Image.new('RGB',(920,690))
            for i,p in enumerate(DEVELOPMENT):
                data,prog,ms=draw(page,p,602+i)
                sheet.paste(Image.open(io.BytesIO(data)).resize((230,230),Image.Resampling.LANCZOS),
                            (230*(i%4),230*(i//4)))
            sheet.save('dev.jpg',quality=96)
        else:
            for i,line in enumerate(Path('ge.jsonl').read_text().splitlines()):
                obj=json.loads(line)
                if args.run!='all' and obj['tag']!='single_object':
                    continue
                dest=folder/f'{i:05d}'
                (dest/'samples').mkdir(parents=True,exist_ok=True)
                (dest/'metadata.jsonl').write_text(line+'\n')
                for j in range(4 if args.run=='single' else 1):
                    seed=40931+4*i+j
                    data,prog,ms=draw(page,obj['prompt'],seed,args.run=='shape')
                    (dest/'samples'/f'{j:05d}.png').write_bytes(data)
                    rows.append(dict(i=i,seed=seed,ms=ms,program=prog))
                if i%25==0:
                    print(i,round(time.perf_counter()-start,1),flush=True)
            Path(args.run+'_draws.json').write_text(json.dumps(rows)+'\n')
        b.close()
    print('done',args.run,len(rows),time.perf_counter()-start)


if __name__=='__main__':
    main()
