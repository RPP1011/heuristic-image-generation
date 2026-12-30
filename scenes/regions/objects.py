"""Isolated diagnostic for all categories. Bypasses text parsing and deformation."""
from pathlib import Path
import json,base64,shutil,hashlib
from playwright.sync_api import sync_playwright

MODES=['grid','regions','detail','remix','source']
JS="""async ([name,view,mode])=>{
  const src=runner.mixed.models.contrast.shapes[name][view];
  const w=806*Math.min(1,src.ratio),h=806*Math.min(1,1/src.ratio);
  const object={name,depth:0,key:(view*21347+2231),ids:[],box:[512-w/2,512-h/2,w,h],
    form:{view,mode:'cutout',flip:false,z:[0,0,0,0,0]}};
  const p={objects:[object],links:[],method:'flat',furniture:{enabled:true},
    support:{active:false},interaction:{active:false},paintProgram:{mode,selected:[0],zone:null,strength:1}};
  const image=await runner.draw(p);
  const c=document.createElement('canvas');c.width=c.height=256;
  c.getContext('2d').drawImage(image,0,0,256,256);
  return [src.id,c.toDataURL().split(',')[1]];
}"""
def main():
    root=Path('objects')
    root.mkdir(exist_ok=True)
    hashes={}
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('region_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        names=page.evaluate("Object.keys(runner.mixed.models.contrast.shapes).sort()")
        assert len(names)==79
        for mode in MODES:
            folder=root/mode
            folder.mkdir(exist_ok=True)
            for name in names:
                for view in range(3):
                    k,raw=page.evaluate(JS,[name,view,mode])
                    pic=base64.b64decode(raw)
                    hashes[mode+'/'+k]=hashlib.sha256(pic).hexdigest()
                    (folder/(k+'.png')).write_bytes(pic)
            print(mode,flush=True)
        b.close()
    assert len(hashes)==1185
    Path('object_hashes.json').write_text(json.dumps(hashes,indent=1)+'\n')
if __name__=='__main__':main()
