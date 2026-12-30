"""Offline batch generation. No target labels pass to the ordinary renderer."""
from pathlib import Path
from playwright.sync_api import sync_playwright
from concurrent.futures import ProcessPoolExecutor
import base64,hashlib,json,shutil,tarfile,io,sys
from time import perf_counter
from contextlib import contextmanager

ROOT=Path('../anchor')
STYLES={'anchor':('anchor',0),'self':('self',0),'palette':('transfer',0),'clarity':('transfer',.65)}
MORE={'chroma':('chroma',0),'luma':('luma',0),'bend':('self',.65),'chroma_bend':('chroma',.65),'luma_bend':('luma',.65)}
VIEWS=['solo','bare','plain','one','center','large']

def archive():
    return tarfile.open(fileobj=io.BytesIO(b''.join(f.read_bytes() for f in sorted((ROOT/'archive').glob('*.chunk')))))

def read(f):return json.loads(Path(f).read_text())
def write(f,v):Path(f).write_text(json.dumps(v,separators=(',',':'))+'\n')
def sha(x):return hashlib.sha256(x).hexdigest()

@contextmanager
def browser():
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(Path('clarity.html').resolve().as_uri())
        page.wait_for_function('record && !document.getElementById("png").disabled')
        yield page
        assert not errors,errors
        b.close()

def draw(page,prompt,seed,style):
    start=perf_counter()
    data,rec=page.evaluate("""([prompt,seed,style,warp])=>{
      $('text').value=prompt;$('seed').value=seed;$('style').value=style;
      $('warp').value=warp;$('isolation').value='scene';paint();
      if(!record||$('png').disabled)throw Error($('error').textContent);
      return [image.toDataURL().split(',')[1],record];
    }""",[prompt,seed,*{**STYLES,**MORE}[style]])
    png=base64.b64decode(data,validate=True)
    return png,rec,1000*(perf_counter()-start)

def single(page,plan,names,mode):
    data=page.evaluate("""([names,mode])=>{
      const p=record.plan;p.inspect={mode,names};
      return engine.draw(p).toDataURL().split(',')[1];
    }""",[names,mode])
    return base64.b64decode(data,validate=True)

def work(args):
    style,part,parts,iso=args
    prompts=read(ROOT/'prompts.json')
    from sys import path
    path.insert(0,str(ROOT.resolve()))
    from inventory import ALIASES
    targets=read(ROOT/'targets.json') if iso else {}
    with archive() as a:
        hashes={k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
        traces={r['key']:r['program'] for r in map(json.loads,a.extractfile('traces.jsonl')) if r['method']=='anchor'}
    folder=Path('out')/style
    folder.mkdir(exist_ok=True,parents=True)
    result={}
    with browser() as page:
        for p in prompts[part::parts]:
            i=p['index']
            if iso and str(i) not in targets:continue
            for j,seed in enumerate(p['seeds']):
                key=f'{i:02d}-{j}'
                png,rec,ms=draw(page,p['text'],seed,style)
                plan=rec['plan']
                baseline=traces[key]
                assert plan['integration']['fit']==baseline['integration']['fit']
                assert plan['background']==baseline['background']
                assert [{k:v for k,v in o.items() if k!='ordinal'} for o in plan['objects']]==baseline['objects']
                assert [{k:v for k,v in o.items() if k!='newBox'} for o in plan['integration']['layers']]==baseline['integration']['layers']
                count=sum('ordinal' in o for o in plan['objects'])
                if not count:assert sha(png)==hashes['anchor/'+key+'.png'],(key,style)
                if not iso:
                    (folder/(key+'.png')).write_bytes(png)
                    result[key]=[sha(png),count]
                    continue
                assert sha(png)==sha((folder/(key+'.png')).read_bytes())
                for label,name in targets[str(i)]['wanted'].items():
                    matched=[o for o in plan['objects'] if ALIASES.get(o['name'],o['name'])==name]
                    if not matched:continue
                    names=sorted({o['name'] for o in matched})
                    row=dict(name=name,n=len(matched),kind='photo' if any('photo' in o for o in matched) else matched[0]['kind'])
                    prefix=key+'-'+label
                    existing={}
                    for m in VIEWS:
                        if m=='one' and len(matched)==1:
                            digest=row['plain']
                        else:
                            b=single(page,plan,names,m)
                            digest=sha(b)
                        dest=folder/(prefix+'-'+m+'.png')
                        if digest in existing:shutil.copyfile(existing[digest],dest)
                        else:dest.write_bytes(b)
                        row[m]=digest
                        existing[digest]=dest
                    result[prefix]=row
            if i%12<parts:print('isolation' if iso else 'scene',style,part,i,flush=True)
    return result

def run(iso,extra=False):
    styles=['anchor','clarity'] if iso else list(MORE if extra else STYLES)
    parts=2 if iso else 1
    data={k:{} for k in styles}
    jobs=[(k,i,parts,iso) for i in range(parts) for k in styles]
    with ProcessPoolExecutor(4) as pool:
        for job,r in zip(jobs,pool.map(work,jobs)):data[job[0]].update(r)
    assert all(len(v)==(106 if iso else 192) for v in data.values())
    if iso:assert set(data['anchor'])==set(data['clarity'])
    write('layers.json' if iso else 'more_hashes.json' if extra else 'hashes.json',data)
if __name__=='__main__':run('--isolate' in sys.argv,'--extra' in sys.argv)
