"""How closely do unposed outputs resemble whole registered source fields?"""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json,shutil
import numpy as np

JS="""async ([name,view])=>{
  const s=db.structures[name][view];
  const img=new Image();img.src='data:image/webp;base64,'+s.whole;
  await img.decode();
  const cv=document.createElement('canvas');cv.width=1024;cv.height=256;
  const ctx=cv.getContext('2d');ctx.drawImage(img,0,0);
  const ref=ctx.getImageData(0,0,1024,256).data;
  const results=[];
  for(const mode of ['whole','blind','predicted','annotated']){
    const cache=new Map();
    for(const key of [142391,723318,99118,444551]){
      const program=runner.assign(s,key,mode);
      const assignment=program.choices.map(r=>r.slot).join('');
      if(cache.has(assignment)){
        results.push({...cache.get(assignment),key});continue;
      }
      const {pixels}=await runner.synth(s,key,mode);
      const errors=[0,0,0,0],hits=[0,0,0,0];
      let total=0,any=0;
      for(let i=0;i<65536;i++){
        const a=4*i;
        if(pixels[a+3]<128)continue;
        total++;
        let close=false;
        for(let j=0;j<4;j++){
          const b=4*((i>>8)*1024+j*256+(i&255));
          const d0=Math.abs(ref[b]-pixels[a]),d1=Math.abs(ref[b+1]-pixels[a+1]),d2=Math.abs(ref[b+2]-pixels[a+2]);
          errors[j]+=d0+d1+d2;
          if(Math.max(d0,d1,d2)<=8){hits[j]++;close=true}
        }
        any+=+close;
      }
      const r={name,view,key,mode,assignment,closest_mae:Math.min(...errors)/(3*total),
        best_share:Math.max(...hits)/total,union_share:any/total};
      cache.set(assignment,r);results.push(r)
    }
  }
  return results
}"""
def main():
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('part_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        names=page.evaluate("Object.keys(db.structures)")
        rows=[]
        for name in names:
            for view in range(3):rows.extend(page.evaluate(JS,[name,view]))
        b.close()
    out={}
    for mode in ('whole','blind','predicted','annotated'):
        subset=[r for r in rows if r['mode']==mode]
        assert len(subset)==276
        out[mode]={k:np.mean([r[k] for r in subset]) for k in ('closest_mae','best_share','union_share')}
        out[mode]['mean_unique_assignments']=np.mean([len({r['assignment'] for r in subset[i:i+4]}) for i in range(0,276,4)])
    assert out['whole']['closest_mae']==0 and out['whole']['best_share']==1
    Path('reuse.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
