"""Canonical-space dependence audit. Includes all views, including those never sampled."""
import json,shutil
from pathlib import Path
from playwright.sync_api import sync_playwright
from batch import setup
import numpy as np

JS="""async ([name,view,key])=>{
  const src=bankForAudit[name][view];
  const {alpha,tiles}=await forms.inputs(src,name,view,[0,1,2,3]);
  const luminance=t=>{
    const L=new Float32Array(65536);
    for(let i=0;i<L.length;i++)L[i]=.299*t[4*i]+.587*t[4*i+1]+.114*t[4*i+2];
    return L;
  };
  const original=tiles.map(luminance);
  const out={};
  const patches=[],all=[];
  for(let y=0;y<256;y+=16)for(let x=0;x<256;x+=16){
    const pixels=[];
    for(let v=y;v<y+16;v++)for(let u=x;u<x+16;u++){
      const i=u+256*v;
      if(alpha[4*i+3]===255){pixels.push(i);all.push(i)}
    }
    if(pixels.length>=192)patches.push(pixels);
  }
  function corr(a,b,indices){
    let x=0,y=0,xx=0,yy=0,xy=0;
    for(const i of indices){
      const u=a[i],v=b[i];
      x+=u;y+=v;xx+=u*u;yy+=v*v;xy+=u*v;
    }
    const n=indices.length;
    const vx=xx-x*x/n,vy=yy-y*y/n;
    if(vx<16*n||vy<16*n)return null;
    return Math.min(1,(xy-x*y/n)/Math.sqrt(vx*vy));
  }
  const pool={};
  for(const mode of ['photo','nearest','mean','strips','quilt','foreign','average','scale']){
    const q=forms.config(src,key,mode);
    const run=forms.mix(alpha,q.indices.map(j=>tiles[j]),mode,q.axis);
    const z=luminance(run.data);
    let count=0,near=0;
    pool[mode]=[];
    for(const p of patches){
      const r=original.map(v=>corr(z,v,p)).filter(x=>x!==null);
      pool[mode].push(r.length?Math.max(...r):null);
      if(r.length){count++;if(Math.max(...r)>=.98)near++}
    }
    out[mode]={count,near,shares:run.shares,global:original.map(v=>corr(z,v,all))};
  }
  const common=patches.map((_,j)=>j).filter(j=>Object.values(pool).every(x=>x[j]!==null));
  for(const [mode,vals] of Object.entries(pool)){
    out[mode].matched=common.length;
    out[mode].rates=[.90,.95,.98,.995].map(t=>common.filter(j=>vals[j]>=t).length)
  }
  return out
}"""

def summarize(records):
    out={}
    for mode in records[0]['methods']:
        rows=[r['methods'][mode] for r in records]
        count=sum(r['count'] for r in rows)
        near=sum(r['near'] for r in rows)
        vals=np.array([r['global'] for r in rows],float)
        common=sum(r['matched'] for r in rows)
        rates=np.sum([r['rates'] for r in rows],axis=0)/common
        out[mode]=dict(common_count=common,common_rates=dict(zip(['0.90','0.95','0.98','0.995'],rates.tolist())),
                       median_max_corr=float(np.nanmedian(np.nanmax(vals,axis=1))),
                       median_anchor_corr=float(np.nanmedian(vals[:,0])),
                       median_max_share=float(np.median([max(r['shares']) for r in rows])) if mode!='scale' else None,
                       lowest_share=float(min(min(r['shares']) for r in rows)) if mode!='scale' else None,
                       high_corr_patches=near,eligible_patches=count,patch_rate=near/count)
    return out

def main():
    bank=json.loads(Path('outlines.json').read_text())
    idx={k:v['image_id'] for k,v in json.loads(Path('sources.json').read_text()).items()}
    photos=json.loads(Path('foreign.json').read_text())
    matches=json.loads(Path('registered.json').read_text())
    foreign={k:v['image_id'] for k,v in photos.items()}
    assert not set(idx.values())&set(foreign.values())
    assert len(matches)==len(idx)==237
    for group in matches.values():
        assert len({foreign[r['source']] for r in group['matches']})==3
    entries=[m for v in matches.values() for m in v['matches']]
    checks=dict(anchor_images=len(set(idx.values())),donor_images=len(set(foreign.values())),
                donor_views=len(foreign),matches=len(entries),
                median_before=float(np.median([r['before'] for r in entries])),
                median_after=float(np.median([r['after'] for r in entries])))
    records=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b,reference=True)
        page.evaluate('x=>{window.bankForAudit=x}',{k:[dict(id=v['id'],alpha=v['alpha']) for v in group] for k,group in bank.items()})
        for name,group in sorted(bank.items()):
            for view,src in enumerate(group):
                key=(int(src['id'][3:])*2654435761)%(2**32)
                rows=page.evaluate(JS,[name,view,key])
                records.append(dict(id=src['id'],key=key,methods=rows))
        b.close()
    Path('audit.json').write_text(json.dumps(records)+'\n')
    report=dict(data=checks,methods=summarize(records))
    Path('reuse.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
if __name__=='__main__':main()
