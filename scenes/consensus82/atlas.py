"""Build and test the standalone class inspector from actual source renders."""
from collections import Counter,defaultdict
from pathlib import Path
import base64,hashlib,json,zipfile,shutil,io
from plan import read
from parts import Bank
from consensus_fit import examples
from playwright.sync_api import sync_playwright
from PIL import Image
rows=defaultdict(list)
support=read('support')
credit={v['image']:' · '.join(str(v[f]) for f in ('title','author','url','license')) for v in read('sources')+read('extra_sources')}
uses=Counter(d for g in ['natural','fresh'] for p in read(g+'_consensus').values() for l in p['layers'] if 'figure' not in l for d in l['donors'])
db=examples(Bank())
for k,(name,sha,prob) in read('source_scores').items():
    path=Path('singles',k+'.png')
    assert sha==hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as im:
        buf=io.BytesIO()
        im.crop((168,168,856,856)).resize((124,124),Image.Resampling.LANCZOS).save(buf,format='WEBP',quality=66)
    r=support[k];p=r['percentile']
    rows[name].append(dict(id=int(k),src=base64.b64encode(buf.getvalue()).decode(),credit=credit[db[int(k)][1]],p=p,d=prob,gap=abs(p-prob),n=uses[int(k)],rank=r['rank'],alt=r['competitor']))
s=Path('atlas.html').read_text().replace('PAYLOAD',json.dumps(rows,separators=(',',':')).replace('<',r'\u003c'))
dest=Path('class-viewer.html');dest.write_text(s)
with zipfile.ZipFile('classes.zip','w') as z:z.writestr(zipfile.ZipInfo('classes.html'),s.encode(),compress_type=zipfile.ZIP_DEFLATED)
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
    p=b.new_page(offline=True,viewport={'width':390,'height':820})
    errors=[];p.on('pageerror',lambda e:errors.append(str(e)))
    p.goto(dest.resolve().as_uri())
    assert p.locator('#cls option').count()==79
    p.click('#next');p.click('#prev')
    p.select_option('#sort','gap');p.locator('summary').first.click()
    assert p.locator('article').count()==len(rows['bicycle']) and p.evaluate('document.body.scrollWidth<=390')
    p.wait_for_function('Array.from(document.images).every(im=>im.naturalWidth===124)')
    assert not errors,errors
    b.close()
print(len(rows),len(support),Path('classes.zip').stat().st_size)
