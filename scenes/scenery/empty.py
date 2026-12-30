"""A negative control. Remove every foreground layer after planning."""
import base64,hashlib,json,shutil,sys
from pathlib import Path
from playwright.sync_api import sync_playwright
from batch import setup

def main():
    out=Path('empty')
    out.mkdir(exist_ok=True)
    rows=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b)
        for i,p in enumerate(json.loads(Path('prompts.json').read_text())):
            for j,seed in enumerate(p['seeds']):
                key=f'{i:02d}-{j}'
                data,ids=page.evaluate("""async ([text,seed])=>{
                  const p=runner.run(text,seed,'seam');
                  p.objects=[];p.links=[];p.interaction.active=false;
                  const c=await runner.draw(p);
                  return [c.toDataURL().split(',')[1],p.scenery.path.map(b=>b.id)];
                }""",[p['text'],seed])
                png=base64.b64decode(data)
                (out/(key+'.png')).write_bytes(png)
                rows.append(dict(key=key,sources=ids,sha256=hashlib.sha256(png).hexdigest()))
        b.close()
    Path('empty.json').write_text(json.dumps(rows)+'\n')

if __name__=='__main__':main()
