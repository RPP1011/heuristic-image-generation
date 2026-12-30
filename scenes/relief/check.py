"""Fixed plan tests for directional response, alpha, normal range and zero-strength identity."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import shutil,json

TEST="""async()=>{
  const stats=[];
  // A circular mask has a known sign for its horizontal surface slope.
  for(const flip of [false,true]){
    const ctx=document.createElement('canvas').getContext('2d');
    for(const side of [-1,1]){
      const p={world:{source:[512+side*327,135],intensity:1},paintProgram:{selected:[0]},
        finish:{tone:false,relief:1,layers:{}}};
      const rgba=new Uint8ClampedArray(256*256*4);
      for(let y=0;y<256;y++)for(let x=0;x<256;x++)if(Math.hypot(x-127.5,y-127.5)<92)
        rgba.set([128,128,128,255],4*(y*256+x));
      const old=rgba.slice();
      finishLayer(p,0,flip,rgba,new Float32Array(65536).fill(128),null,ctx);
      const map=reliefMaps.get(p);
      let a=0,b=0,err=0,n=0;
      for(let i=0;i<65536;i++){
        if(rgba[i*4+3]!==old[i*4+3])throw Error('opacity');
        if(!rgba[i*4+3])continue;
        const q=Array.from(map.data.slice(i*4,i*4+3),v=>v/127.5-1);
        err=Math.max(err,Math.abs(Math.hypot(...q)-1));
        if(((i%256<128)!==flip)===(side<0))a+=rgba[4*i];else b+=rgba[4*i];
        n++;
      }
      if(a<=b||err>.007)throw Error('light or normals');
      stats.push({flip,side,difference:2*(a-b)/n,error:err});
    }
  }
  const digest=async p=>{
    const canvas=await runner.draw(p);
    return canvas.toDataURL();
  }
  const tests=[];
  for(let i=0;i<32;i+=2){
    const {text,seeds}=db.prompts[i],seed=seeds[0];
    const run=(mode,o={})=>runner.run(text,seed,mode,o);
    const original=await digest(run('directed'));
    const zero=await digest(run('relief',{relief:0,grain:0}));
    const grain=await digest(run('grain',{grain:0}));
    const tone=await digest(run('tone'));
    const joint=await digest(run('joint',{relief:0,grain:0}));
    if(original!==zero||original!==grain||tone!==joint)throw Error('zero strength '+i);
    tests.push(i);
  }
  return {stats,zero_strength:tests};
}"""
def main():
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        p=b.new_page(offline=True)
        p.goto(Path('relief_studio.html').resolve().as_uri())
        p.wait_for_function("record && !document.getElementById('png').disabled")
        result=p.evaluate(TEST)
        b.close()
    print(result)
    Path('checks.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
