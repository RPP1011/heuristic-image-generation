"""Use the same suggestion shown in the studio. Preserve failures and omissions."""
import json
import shutil
import time
from pathlib import Path
from playwright.sync_api import sync_playwright
from batch import setup, draw


def main():
    records=json.loads(Path('prompts.json').read_text())
    root=Path('out')
    v=Path('.') if Path('ground.js').exists() else Path('../vector')
    modes=('predict','coded','vector','coarse')
    for mode in modes:
        (root/mode).mkdir(exist_ok=True,parents=True)
    results=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(browser)
        page.add_script_tag(path=str(v/'ground.js'))
        page.evaluate('s=>window.phrases=JSON.parse(s).phrases',(v/'../phrases.json' if v!=Path('.') else Path('phrases.json')).read_text())
        for item in records:
            for j,seed in enumerate(item['seeds']):
                key=f"{item['index']:02d}-{j}"
                projection=page.evaluate("""p=>{
                  const start=performance.now();
                  let reduced;
                  try {engine.parse(p);reduced={prompt:p,strict:true}}
                  catch{reduced=suggest(p,engine,phrases)||{error:'No recognized object'}}
                  return {...reduced,parse_ms:performance.now()-start}
                }""",item['text'])
                row=dict(key=key,seed=seed,**projection)
                if 'error' not in row:
                    row['ms']={}
                    for mode in modes:
                        data,prog,elapsed=draw(page,row['prompt'],seed,mode)
                        assert prog==row.setdefault('program',prog)
                        row['ms'][mode]=elapsed+row['parse_ms']
                        (root/mode/(key+'.png')).write_bytes(data)
                results.append(row)
            print(key,projection.get('prompt'),flush=True)
        browser.close()
    Path('caption_draws.json').write_text(json.dumps(results,indent=1)+'\n')


if __name__=='__main__':
    main()
