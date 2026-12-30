"""Single-image CLI. Run python build.py --extract once before use."""
import argparse
import json
from pathlib import Path
import shutil
from batch import setup, draw, sync_playwright, MODES


def main():
    p=argparse.ArgumentParser()
    p.add_argument('prompt')
    p.add_argument('--seed',type=int,default=41111)
    p.add_argument('--mode',choices=MODES+['vector'],default='predict')
    p.add_argument('--simplify',action='store_true',help='allow explicitly logged phrase projection')
    p.add_argument('--out',type=Path,default=Path('surface.png'))
    a=p.parse_args()
    if not 0<=a.seed<2**32:
        p.error('seed must be an unsigned 32-bit integer')
    if a.out.suffix.lower()!='.png':
        p.error('choose a .png output file')
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(browser)
        ground=Path('ground.js') if Path('ground.js').exists() else Path('../vector/ground.js')
        page.add_script_tag(path=str(ground))
        parent=Path('.') if Path('phrases.json').exists() else Path('..')
        plan=page.evaluate("""([text,words])=>{
          try{engine.parse(text);return {prompt:text,strict:true}}
          catch(e){return suggest(text,engine,JSON.parse(words).phrases)}
        }""",[a.prompt,(parent/'phrases.json').read_text()])
        if not plan:
            p.error('No supported subject')
        if not plan.get('strict') and not a.simplify:
            p.error('Only a reduced prompt is available. Pass --simplify to render '+repr(plan['prompt']))
        data,program,elapsed=draw(page,plan['prompt'],a.seed,a.mode)
        browser.close()
    import gzip
    folder=Path('../vector/model')
    if folder.exists():
        credits=json.loads(gzip.decompress(b''.join((folder/f'part{i}.chunk').read_bytes() for i in range(2))))[1]
    else:
        credits=json.loads(Path('credits.json').read_text())
    sources={k:credits[str(k)] for obj in program for k in obj['ids']}
    trace=dict(input=a.prompt,plan=plan,mode=a.mode,seed=a.seed,program=program,
               render_ms=elapsed,sources=sources,adaptation='Recomposed fragments under CC BY-SA 4.0',
               originals='COCO 4 = CC BY 2.0, 5 = CC BY-SA 2.0')
    a.out.write_bytes(data)
    a.out.with_suffix('.json').write_text(json.dumps(trace,indent=2)+'\n')
    print(a.out,plan['prompt'])


if __name__=='__main__':
    main()
