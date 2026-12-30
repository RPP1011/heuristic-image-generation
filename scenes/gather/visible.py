"""Count how much of each foreground layer survives later layers, without reading labels from pixels."""
import json,shutil,sys
from pathlib import Path
from build import packed
import numpy as np

# Intercept only the final layer placements. Rerasterize each at 1/4 resolution
# with the same transform. Exclude the drop shadow, then composite alpha in reverse.
SCRIPT="""([text,seed,mode])=>{
 const p=engine.run(text,seed,mode),masks=[];
 const proto=CanvasRenderingContext2D.prototype,base=proto.drawImage;
 proto.drawImage=function(source,...args){
   if(this.canvas.width===1024 && source.width===640){
     const c=document.createElement('canvas');c.width=c.height=256;
     const ctx=c.getContext('2d'),t=this.getTransform();
     ctx.setTransform(t.a/4,t.b/4,t.c/4,t.d/4,t.e/4,t.f/4);
     base.call(ctx,source,...args);
     masks.push(ctx.getImageData(0,0,256,256).data);
   }
   return base.call(this,source,...args);
 };
 try{engine.draw(p)}finally{proto.drawImage=base}
 if(masks.length!==p.objects.length)throw Error('Unexpected layer count');
 const free=new Float32Array(65536);free.fill(1);
 const layers=[];
 for(let i=masks.length-1;i>=0;i--){
   let visible=0,total=0;
   for(let j=0;j<free.length;j++){
     const a=masks[i][4*j+3]/255;total+=a;visible+=a*free[j];free[j]*=1-a;
   }
   layers.unshift([p.objects[i].name,Math.round(total),Math.round(visible)]);
 }
 return layers;
}"""
def measure():
    from playwright.sync_api import sync_playwright
    rows=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('gather_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        for p in json.loads(Path('prompts.json').read_text())[:48]:
            for j,seed in enumerate(p['seeds']):
                for m in ['habitat','grid','pooled','raw','gather']:
                    layers=page.evaluate(SCRIPT,[p['text'],seed,m])
                    assert len(layers)==p['count'] and all(x[0]==p['subject'] for x in layers)
                    rows.append(dict(method=m,key=f"{p['index']:02d}-{j}",layers=layers))
        b.close()
    Path('visible.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
    if Path("archive/a00.chunk").exists():report()
def report():
    rows=json.loads(Path('visible.json').read_text())
    with packed('archive') as a:
        scores={(r['method'],r['key']):r for r in json.load(a.extractfile('scores.json'))}
    for m in ['habitat','grid','pooled','raw','gather']:
        x=[r for r in rows if r['method']==m]
        assert len(x)==96
        visible=[min(v/max(t,1) for _,t,v in r['layers']) for r in x]
        area=[sum(v for _,t,v in r['layers'])/65536 for r in x]
        count=sum(scores[m,r['key']]['caption_pair'] for r in x)
        print(m,'mean minimum visible fraction, images with a member below half, coverage, count caption wins',
               round(float(np.mean(visible)),4),sum(v<.5 for v in visible),round(float(np.mean(area)),4),count)
if __name__=='__main__':{'measure':measure,'report':report}[sys.argv[1]]()
