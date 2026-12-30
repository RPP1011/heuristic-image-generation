"""Measure coverage on independently rasterized full-size alpha layers."""
from batch import setup
import base64,hashlib,json,shutil
from pathlib import Path
from playwright.sync_api import sync_playwright

JS="""async ([text,seed,mode])=>{
 const p=runner.run(text,seed,mode),pic=await runner.draw(p);
 const op=p.support;
 if(!op.active)throw Error('No supported pair');
 async function raster(i){
   const l=await runner.mixed.models.contrast.forms.layer(p,i);
   const c=document.createElement('canvas');c.width=c.height=1024;
   const g=c.getContext('2d');g.drawImage(l.canvas,...l.args);
   return g.getImageData(0,0,1024,1024).data;
 }
 const [a,b]=await Promise.all([raster(op.s),raster(op.t)]);
 let totalA=0,totalB=0,both=0,columns=0,touch=0;
 const foreground=p.objects[op.s].depth>p.objects[op.t].depth||
    (p.objects[op.s].depth===p.objects[op.t].depth&&op.s>op.t);
 for(let x=0;x<1024;x++){
   let bottom=-1;
   for(let y=0;y<1024;y++){
     const k=4*(1024*y+x)+3,A=a[k]>=128,B=b[k]>=128;
     if(A)totalA++;
     if(B)totalB++;
     if(A&&B)both++;
     if(A&&(foreground||!B))bottom=y;
   }
   if(bottom<0)continue;
   columns++;
   for(let y=bottom+1;y<=Math.min(1023,bottom+16);y++){
     if(b[4*(1024*y+x)+3]>=128){touch++;break}
   }
 }
 return {columns,touch,totalA,totalB,both,foreground,png:pic.toDataURL().split(',')[1]};
}"""
def main():
    expected={f:h for h,f in [s.split() for s in Path('hashes.txt').read_text().splitlines()]}
    out={}
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(browser)
        for mode in ('camera','boxes','snap','contact'):
            for p in json.loads(Path('prompts.json').read_text())[:32:2]:
                for j,seed in enumerate(p['seeds']):
                    k=f"{mode}/{p['index']:02d}-{j}"
                    r=page.evaluate(JS,[p['text'],seed,mode])
                    assert hashlib.sha256(base64.b64decode(r.pop('png'))).hexdigest()==expected[k+'.png']
                    out[k]=r
            print(mode,flush=True)
        browser.close()
    Path('layers.json').write_text(json.dumps(out)+'\n')
if __name__=='__main__':main()
