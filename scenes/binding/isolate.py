"""Isolate every eligible seat at its recorded scale. Never feed detections back to generation."""
from pathlib import Path
import json,base64,hashlib,shutil
from build import packed

JS="""async p=>{
  const o=p.objects[0];
  const image=await runner.draw(p);
  return image.toDataURL().split(',')[1]
}"""

def render():
    from playwright.sync_api import sync_playwright
    with packed('archive') as a:
        programs={(r['method'],r['key']):r['program'] for r in map(json.loads,a.extractfile('traces.jsonl'))}
    prompts=json.loads(Path('prompts.json').read_text())
    root=Path('isolated')
    root.mkdir(exist_ok=True)
    records=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('binding_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        for (mode,key),program in programs.items():
            if mode!='joint' or 'seat' not in program['binding']:continue
            p=prompts[int(key[:2])]
            if p['group']!='seat':continue
            label=p['surface']
            if not all(any(o['name']==label for o in programs[m,key]['objects']) for m in ['detail','joint']):continue
            for m in ['detail','joint']:
                q=programs[m,key]
                o=next(o for o in q['objects'] if o['name']==label)
                plan=dict(objects=[o],links=[],interaction={'active':False},support={'active':False},
                    setting=q['setting'],paintProgram=dict(q['paintProgram'],selected=[0]),
                    furniture={'enabled':True},binding={},method='flat')
                raw=base64.b64decode(page.evaluate(JS,plan))
                path=root/(m+'-'+key+'.png')
                path.write_bytes(raw)
                records.append(dict(key=key,mode=m,label=label,view=o['form']['view'],
                    box=o['box'],sha256=hashlib.sha256(raw).hexdigest()))
        b.close()
    assert len(records)>0 and len(records)%2==0
    (root/'manifest.json').write_text(json.dumps(records))
    print(len(records))

def score():
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights,maskrcnn_resnet50_fpn_v2
    w=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model=maskrcnn_resnet50_fpn_v2(weights=w).eval().cuda()
    root=Path('isolated')
    records=json.loads((root/'manifest.json').read_text())
    with packed('archive') as a:det=json.load(a.extractfile('detections.json'))
    with torch.inference_mode():
        for i in range(0,len(records),3):
            rows=records[i:i+3]
            pics=[]
            for r in rows:
                f=root/(r['mode']+'-'+r['key']+'.png')
                assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256']
                with Image.open(f) as im:pics.append(to_tensor(im.convert('RGB')).cuda())
            for r,o in zip(rows,model(pics)):
                n=w.meta['categories'].index(r['label'])
                v=o['scores'][o['labels']==n].tolist()
                r['alone']=max(v,default=0.)
                r['composed']=det[r['mode']+'/'+r['key']].get(r['label'],[0])[0]
    for m in ['detail','joint']:
        for name in ['chair','bench']:
            sel=[r for r in records if r['mode']==m and r['label']==name]
            print(m,name,len(sel),[sum(r[k]>=.5 for r in sel) for k in ['alone','composed']])
    Path('isolation.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':
    import sys
    if '--score' in sys.argv:score()
    else:render()
