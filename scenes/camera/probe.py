"""Secondary targeted probe of explicit framing instructions."""
import hashlib,json,shutil
from pathlib import Path
from playwright.sync_api import sync_playwright
from batch import setup,sample

def main():
    out=Path('probe/directed')
    out.mkdir(exist_ok=True,parents=True)
    prompts=json.loads(Path('prompts.json').read_text())
    results={}
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b)
        page.add_script_tag(path='direct.js')
        page.evaluate("()=>{window.runner=directedModel(window.runner)}")
        for p in prompts[:32]:
            for j,seed in enumerate(p['seeds']):
                k=f"{p['index']:02d}-{j}"
                path=out/(k+'.png')
                plan=sample(page,p['text'],seed,'directed',path)['program']
                results[k]=dict(hash=hashlib.sha256(path.read_bytes()).hexdigest(),boxes={o['name']:o['box'] for o in plan['objects']},
                                directions=plan['camera'].get('instructions'))
        b.close()
    Path('probe.json').write_text(json.dumps(results)+'\n')
if __name__=='__main__':main()
