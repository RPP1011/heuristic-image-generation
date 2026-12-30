"""Probe opacity recovery from paired 8-bit renders at a fixed camera pose."""
from build import build, root
import subprocess
build()
js=(root/'factor_lab.html').read_text().split('<script>')[1].split('const $=')[0]
probe=r"""
function observe(c,z,bands) {
  const white=render(c,z,bands,1),black=render(c,z,bands,0);
  const quant=x=>Math.round(255*x)/255;
  let areas=[0,0,0],loss=[0,0];
  for(let i=0;i<4096;i++){
    let w=0,b=0;
    for(let j=3*i;j<3*i+3;j++){
      w+=quant(white.out[j])/3;
      b+=quant(black.out[j])/3;
    }
    const truth=white.mask[i],single=clip((.97-w)/.23),paired=clip(1-w+b);
    areas[0]+=truth;areas[1]+=single;areas[2]+=paired;
    loss[0]+=Math.abs(single-truth)/4096;loss[1]+=Math.abs(paired-truth)/4096;
  }
  return {areas,loss,mask:white.mask};
}
const result=[];
for(let c=0;c<6;c++){
  for(let seed=1;seed<=256;seed++){
    let A=drawShoe(c,seed),B=drawShoe(c,seed+10000),z=A.z.slice(),bands=noiseBands(A.noise);
    const before=observe(c,z,bands);
    z.set(B.z.subarray(28,43),28);
    const after=observe(c,z,bands);
    if(!before.mask.every((v,i)=>v===after.mask[i]))throw Error('Mask drift');
    result.push({category:c,seed,loss:before.loss,
      drift:[1,2].map(i=>Math.abs(before.areas[i]-after.areas[i])/before.areas[0])});
  }
}
console.log(JSON.stringify(result));
"""
import json
import numpy as np
rows=json.loads(subprocess.check_output(['node'],input=(js+probe).encode()))
summary=dict(pairs=len(rows))
for j,label in enumerate(['white_only','white_and_black']):
    drift=np.array([r['drift'][j] for r in rows])
    summary[label]=dict(mask_mae=float(np.mean([r['loss'][j] for r in rows])),
        median_area_drift=float(np.median(drift)),p95_area_drift=float(np.quantile(drift,.95)),
        over_five_percent=int((drift>.05).sum()))
print(summary)
(root/'model/backgrounds.json').write_text(json.dumps(summary,indent=2))
