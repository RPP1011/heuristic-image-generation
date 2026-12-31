"""Offline batch generation. No target labels pass to the ordinary renderer."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import base64,hashlib,json,shutil
from time import perf_counter
from contextlib import contextmanager

def read(f):return json.loads(Path(f).read_text())
def write(f,v):Path(f).write_text(json.dumps(v,separators=(',',':'))+'\n')
def sha(x):return hashlib.sha256(x).hexdigest()

@contextmanager
def browser(studio='tandem'):
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(Path(studio+'.html').resolve().as_uri())
        page.wait_for_function('record && !document.getElementById("png").disabled')
        yield page
        assert not errors,errors
        b.close()

def draw(page,prompt,seed,style):
    start=perf_counter()
    data,rec=page.evaluate("""([prompt,seed,mode])=>{
      $('text').value=prompt;$('seed').value=seed;$('style').value='chroma';$('constraint').value='perch';$('wardrobe').value='tailor';$('pairMode').value=mode;$('join').value=1;$('bendBody').value='.86';reversed=false;
      $('warp').value=0;$('isolation').value='scene';paint();
      if(!record||$('png').disabled)throw Error($('error').textContent);
      return [image.toDataURL().split(',')[1],record];
    }""",[prompt,seed,style])
    png=base64.b64decode(data,validate=True)
    return png,rec,1000*(perf_counter()-start)

