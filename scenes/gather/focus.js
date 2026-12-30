// Optional close framing for isolated groups. Solve for scale and spacing together.
function focusEngine(bank){
  const impl=repairEngine(bank);
  function run(text,seed=123,mode='gather',opts={}){
    if(mode!=='focus')return impl.run(text,seed,mode,opts);
    const p=impl.run(text,seed,'gather',opts),c=p.cluster;
    if(!c||p.objects.length!==c.n)return p;
    const cols=Math.ceil(Math.sqrt(c.n)),target=.96/cols;
    // Preserve the learned scale ordering but bring small members toward a common scale.
    const unit=c.unit.map(([x,y,s])=>[x,y,.3*s+.7*target]);
    for(let step=0;step<48;step++){
      for(const [i,a] of unit.entries())for(const b of unit.slice(0,i)){
        const d=Math.abs(a[0]-b[0])>=Math.abs(a[1]-b[1])?0:1;
        const gap=1.02*(a[2]+b[2])*.5-Math.abs(a[d]-b[d]);
        if(gap<=0)continue;
        const shift=(a[d]>=b[d]?1:-1)*gap*.5;
        a[d]+=shift;b[d]-=shift;
      }
      for(const x of unit)for(let d=0;d<2;d++){
        const limit=.5-x[2]*.5;
        x[d]=Math.min(limit,Math.max(-limit,x[d]));
      }
    }
    c.close=unit;
    for(const o of p.objects){
      const [x,y,s]=unit[o.member];
      o.xy=[512+866*x,512+866*y];o.scale=s*866/240;
    }
    p.mode='focus';return p;
  }
  return {run,draw:impl.draw,layout:impl.layout};
}
