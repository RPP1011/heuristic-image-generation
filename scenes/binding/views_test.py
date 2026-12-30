"""Post-hoc view intervention. Enumerate every support view on the same activated draws."""
from build import packed
from pathlib import Path
import json,base64,hashlib,shutil

JS="""async ([text,seed,index])=>{
    const p=runner.run(text,seed,'joint');
    const op=p.binding.seat;
    const surface=p.objects[op.t];
    surface.form.view=op.view=index;
    const img=await runner.draw(p);
    return [img.toDataURL().split(',')[1],surface.box,op.site];
}"""

def render():
    from playwright.sync_api import sync_playwright
    prompts=json.loads(Path('prompts.json').read_text())
    root=Path('intervene')
    root.mkdir(exist_ok=True)
    with packed('archive') as a:
        plans={r['key']:r['program'] for r in map(json.loads,a.extractfile('traces.jsonl')) if r['method']=='joint'}
        hashes={k:h for h,k in (r.decode().split() for r in a.extractfile('hashes.txt'))}
    records=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        p=browser.new_page(offline=True)
        p.goto(Path('binding_studio.html').resolve().as_uri())
        p.wait_for_function("record && !document.getElementById('png').disabled")
        for key,plan in plans.items():
            op=plan['binding'].get('seat')
            q=prompts[int(key[:2])]
            if not op or q['group']!='seat':continue
            assert op['name']==q['surface']
            for v in range(3):
                data,box,site=p.evaluate(JS,[q['text'],q['seeds'][int(key[-1])],v])
                pic=base64.b64decode(data)
                h=hashlib.sha256(pic).hexdigest()
                if v==op['view']:assert h==hashes['joint/'+key+'.png'],(key,v)
                (root/f'{key}-{v}.png').write_bytes(pic)
                records.append(dict(key=key,label=op['name'],subject=q['subject'],view=v,original=op['view'],
                                    box=box,site=site,sha256=h))
        browser.close()
    (root/'manifest.json').write_text(json.dumps(records))
    print(len(records),'renders including',sum(r['original']==r['view'] for r in records),'exact matches')

def score():
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights,maskrcnn_resnet50_fpn_v2
    w=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model=maskrcnn_resnet50_fpn_v2(weights=w).eval().cuda()
    root=Path('intervene')
    rows=json.loads((root/'manifest.json').read_text())
    with torch.inference_mode():
        for i in range(0,len(rows),3):
            batch=rows[i:i+3]
            imgs=[]
            for r in batch:
                f=root/(r['key']+'-'+str(r['view'])+'.png')
                assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256']
                with Image.open(f) as im:imgs.append(to_tensor(im.convert('RGB')).cuda())
            for r,o in zip(batch,model(imgs)):
                for label in ('label','subject'):
                    idx=w.meta['categories'].index(r[label])
                    r[label+'_score']=max(o['scores'][o['labels']==idx].tolist(),default=0.)
    for k in ['chair','bench']:
        for v in range(3):
            sel=[r for r in rows if r['label']==k and r['view']==v]
            print(k,v,len(sel),sum(r['label_score']>=.5 for r in sel),
                  sum(min(r['label_score'],r['subject_score'])>=.5 for r in sel))
    Path('views_test.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':
    import sys
    if '--score' in sys.argv:score()
    else:render()
