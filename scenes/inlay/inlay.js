// Learnable choices are in bank.regions. Each program owns its operations.
function inlayEngine(bank){
  const old=fusionEngine(bank);
  function mix(a){
    a=Math.imul(a^(a>>>16),0x7feb352d);
    a=Math.imul(a^(a>>>15),0x846ca68b);
    return (a^(a>>>16))>>>0;
  }
  function run(text,seed=123,mode='inlay',opts={}){
    if(['natural','fusion'].includes(mode))return old.run(text,seed,mode,opts);
    if(!['grain','wash','inlay'].includes(mode))throw Error('Unknown renderer');
    const plan=old.run(text,seed,mode==='grain'?'natural':'fusion',opts);
    plan.mode=mode;
    let first=true;
    for(const o of plan.objects){
      if(!o.photo)continue;
      const f=o.photo,view=bank.regions[o.category][f.view];
      const ops=view.regions.map(r=>{
        const h=mix(o.key^Math.imul(r.id+5,0x9e3779b9));
        const edit=first&&opts.region===r.id;
        const index=Number((h%10)<3)^Number(!!(edit&&opts.alternate));
        const source=r.options[index];
        return {id:r.id,pixels:r.pixels,center:[r.x,r.y],alternatives:r.options,
          source,priority:r.priority,gain:.84+.36*((h>>>10)%1024)/1023,
          paint:edit&&opts.invert?!r.paint:r.paint};
      });
      const area=ops.reduce((s,r)=>s+r.pixels,0);
      const coverage=ops.reduce((s,r)=>s+(r.paint?r.pixels:0),0)/area;
      const strength=opts.amount??.9;
      for(const r of ops)r.tint=f.tint?strength*(mode==='wash'?coverage:Number(r.paint)):0;
      o.regions={ops,coverage,area,strength,overlay:first&&!!opts.overlay};
      first=false;
    }
    return plan;
  }
  return {run,draw:old.draw};
}

function regionLayer(c,tile,o,p,bank){
  const f=o.photo,v=bank.fields[o.category][f.view];
  const idx=atob(v.index),pal=atob(v.palette),data=atob(bank.regions[o.category][f.view].data);
  const ctx=tile.getContext('2d'),im=ctx.createImageData(128,128),d=im.data;
  const paint=f.tint?.slice(1).match(/../g).map(s=>parseInt(s,16));
  const colors=[];
  for(let j=0;j<pal.length;j+=6){
    colors.push([0,1,2].map(k=>(1-f.t)*pal.charCodeAt(j+k)+f.t*pal.charCodeAt(j+k+3)));
  }
  let pos=0;
  for(let i=0;i<idx.length;i++){
    const code=idx.charCodeAt(i);
    if(!code)continue;
    const r=o.regions.ops[data.charCodeAt(pos++)],packed=data.charCodeAt(pos++);
    const q=(r.source===r.alternatives[0]?packed&15:packed>>4)-7;
    const detail=r.gain*1.4*q*Math.abs(q);
    const color=colors[code-1];
    const l=.25*color[0]+.60*color[1]+.15*color[2]+detail;
    for(let k=0;k<3;k++){
      let v=color[k]+detail;
      if(r.tint){
        // A midtone takes the requested hue. Preserve dark and light markings.
        const pigment=l<128?paint[k]*l/128:paint[k]+(255-paint[k])*(l-128)/127;
        v+=r.tint*(pigment-v);
      }
      if(o.regions.overlay)v=45+((r.id*67+k*89)%181);
      d[4*i+k]=v;
    }
    d[4*i+3]=255;
  }
  if(pos!==data.length)throw Error('Incompatible region map');
  ctx.putImageData(im,0,0);
  const g=c.getContext('2d'),w=528*Math.min(1,f.ratio),h=528*Math.min(1,1/f.ratio);
  g.save();g.translate(320,320);g.rotate(f.theta);g.scale(f.flip?-1:1,1);
  g.drawImage(tile,-w/2,-h/2,w,h);g.restore();
  if(p.shade&&!o.regions.overlay)illuminate(g,p);
  return c;
}
