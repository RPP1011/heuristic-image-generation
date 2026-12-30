"""Independent table prompts. Primary comparison is detection at .50, solid vs contact."""
import json,re,random,zipfile,hashlib
from pathlib import Path
from playwright.sync_api import sync_playwright
from sample import generate
import shutil

def choose():
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    rng=random.Random(219852)
    previous=set();images=set()
    for folder in ('support','support/observed','camera','scenery','structure','structure/colors','grammar','glyphs','interact','views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
        for p in json.loads(Path('../'+folder+'/prompts.json').read_text()):
            if 'image' in p:images.add(p['image'])
            if 'text' in p:previous.add(norm(p['text']))
    with zipfile.ZipFile('anno.zip') as z:
        def get(k):return json.loads(z.read('annotations/captions_'+k+'2017.json'))['annotations']
        ann=json.loads(z.read('annotations/instances_val2017.json'))
        table=next(r['id'] for r in ann['categories'] if r['name']=='dining table')
        accepted={r['image_id'] for r in ann['annotations'] if r['category_id']==table and not r['iscrowd']}
        previous.update(norm(r['caption']) for r in get('train'))
        captions=sorted(get('val'),key=lambda r:r['id'])
    rng.shuffle(captions)
    prompts=[]
    for r in captions:
        i=r['image_id']
        text=norm(r['caption'])
        if i in images or i not in accepted or text in previous:continue
        if not set(text.split())&{'table','tables'}:continue
        images.add(i);previous.add(text)
        prompts.append(dict(index=len(prompts),image=i,caption_id=r['id'],group='table',text=r['caption'].strip(),seeds=[rng.randrange(2**31) for _ in range(2)]))
        if len(prompts)==48:break
    assert len(prompts)==48
    return prompts

def test():
    rows=choose()
    root=Path('confirm')
    root.mkdir(exist_ok=True)
    path=root/'prompts.json'
    data=json.dumps(rows,indent=2)+'\n'
    if path.exists():assert path.read_text()==data
    path.write_text(data)
    print('Prompts',hashlib.sha256(data.encode()).hexdigest(),flush=True)
    with sync_playwright() as pw,open(root/'traces.jsonl','w') as log:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('support_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        for mode in ('contact','solid','seat'):
            dest=root/'out'/mode
            dest.mkdir(parents=True,exist_ok=True)
            for p in rows:
                for j,seed in enumerate(p['seeds']):
                    key=f"{p['index']:02d}-{j}"
                    pic,record,ms=generate(page,p['text'],seed,mode)
                    (dest/(key+'.png')).write_bytes(pic)
                    print(json.dumps(dict(method=mode,key=key,program=record['plan'])),file=log)
            print(mode,flush=True)
        b.close()

if __name__=='__main__':test()
