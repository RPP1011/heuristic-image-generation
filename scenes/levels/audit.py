"""Test photo identifiability before placement. Use only pixels inside all three views."""
from batch import setup,sync_playwright,shutil,Path,json
import numpy as np

JS="""async name=>{
  const result=[];
  for(let view=0;view<3;view++){
    const o={name,key:325+view,box:[0,0,1,1]},plan={objects:[o],links:[]};
    const runs={};
    for(const mode of ['two','gray','color','scrambled','photo']){
      const canvas=document.createElement('canvas');canvas.width=canvas.height=256;
      const c=canvas.getContext('2d');
      o.box=[0,0,1,1];
      forms.apply(plan,mode,{view});
      await forms.inspect(c,plan,0);
      runs[mode]=c.getImageData(0,0,256,256).data;
    }
    result.push(runs);
  }
  const all=[];
  for(let y=3;y<253;y++)for(let x=3;x<253;x++){
    const j=4*(y*256+x);
    if(result.every(r=>[0,-12,12,-3072,3072].every(d=>r.photo[j+d+3]===255)))all.push(j)
  }
  function lum(arr){
    const a=all.map(j=>.299*arr[j]+.587*arr[j+1]+.114*arr[j+2]);
    const mean=a.reduce((x,y)=>x+y,0)/a.length;
    const norm=Math.sqrt(a.reduce((s,v)=>s+(v-mean)**2,0));
    return a.map(v=>(v-mean)/Math.max(.0001,norm))
  }
  function values(arr){
    const a=[];
    for(let k=0;k<arr.length;k+=4)if(arr[k+3]===255)a.push((arr[k]<<16)+(arr[k+1]<<8)+arr[k+2]);
    return a.sort((a,b)=>a-b)
  }
  for(const r of result){
    const a=values(r.color),b=values(r.scrambled);
    if(a.length!==b.length||a.some((v,j)=>v!==b[j]))throw Error('Permutation changed histogram '+name);
  }
  const photos=result.map(r=>lum(r.photo));
  const stats={pixels:all.length};
  for(const mode of ['two','gray','color','scrambled']){
    stats[mode]=result.map(r=>{
      const L=lum(r[mode]);
      return photos.map(p=>L.reduce((s,x,i)=>s+x*p[i],0))
    })
  }
  return stats
}"""

def main():
    names=json.loads(Path('contours.json').read_text())
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b,reference=True)
        data={name:page.evaluate(JS,name) for name in sorted(names)}
        b.close()
    good=[r for r in data.values() if r['pixels']>=256]
    out=dict(classes=len(good),n=3*len(good),histograms=3*len(data))
    for mode in ('two','gray','color','scrambled'):
        v=np.array([r[mode] for r in good])
        out[mode]=dict(correct=int((v.argmax(-1)==np.arange(3)).sum()),
                       median=float(np.median(np.diagonal(v,axis1=1,axis2=2))))
    Path('audit.json').write_text(json.dumps(data)+'\n')
    Path('reuse.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
