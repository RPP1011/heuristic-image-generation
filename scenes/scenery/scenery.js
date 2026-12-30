// Caption-conditioned image quilting. All inference runs locally on the CPU.
function sceneryModel(db,engine,solver,rig,land){
  const layers=new WeakMap(),{levels,names}=db.bands;
  const base=structureModel(db,engine,solver,rig,{infer:land.infer,paint(ctx,s){
    if(layers.has(s))ctx.drawImage(layers.get(s),0,0);
    else land.paint(ctx,s);
  }});
  const sources=new Map(levels.flat().map(b=>[b.id,b]));
  function noise(seed,id){
    let n=seed^Math.imul(id,0x9e3779b9);
    n=Math.imul(n^(n>>>16),0x7feb352d);
    n=Math.imul(n^(n>>>15),0x846ca68b);
    const u=(((n^(n>>>16))>>>0)+.5)/4294967296;
    return -Math.log(-Math.log(u));
  }
  function choose(setting,seed,edit){
    const lookup=Object.fromEntries(setting.layers.map(l=>[l.name,l.column]));
    function profile(y){
      const t=Math.min(5,Math.max(0,y*6-.5)),i=Math.floor(t),a=t-i;
      const p=names.map(n=>((1-a)*lookup[n][i]+a*lookup[n][Math.min(i+1,5)])**1.7);
      const sum=p.reduce((x,y)=>x+y,0);
      return p.map(x=>x/sum);
    }
    function affinity(a,b){
      let v=0;
      for(let i=0;i<a.length;i++)v+=Math.sqrt(a[i]*b[i]);
      return v;
    }
    function link(a,b){
      let d=0;
      for(let i=0;i<24;i++)d+=Math.abs(a.edges[1][i]-b.edges[0][i]);
      return .12*(1-affinity(a.rows[3],b.rows[0]))+.32*d/(24*255);
    }
    // First-order dynamic program, exactly minimizing the perturbed path cost.
    let prev=[];
    for(let i=0;i<3;i++){
      const weights=[0,1,2,3].map(j=>profile((i*288+(j+.5)*112)/1024));
      const lock=edit.lock?.[i];
      prev=levels[i].filter(b=>!lock||b.id===lock).map(b=>{
        let best=Infinity,prior=null;
        for(const r of prev){
          const c=r.cost+link(r.band,b);
          if(c<best){best=c;prior=r}
        }
        const fit=b.rows.reduce((s,h,j)=>s+.25*affinity(h,weights[j]),0);
        const local=1-fit+.27*b.filled-.034*noise(seed,b.id);
        return {band:b,prior,fit,cost:(prior?best:0)+local};
      });
      if(!prev.length)throw Error('Unknown source for scenery level '+i);
    }
    const path=[];
    for(let r=prev.sort((a,b)=>a.cost-b.cost)[0];r;r=r.prior){
      path.unshift({id:r.band.id,fit:r.fit,category:r.band.category});
    }
    return path;
  }

  const W=1024,H=448,step=288,overlap=H-step;
  function canvas(h){
    const c=document.createElement('canvas');c.width=W;c.height=h;return c;
  }
  async function decode(id){
    const im=new Image();
    im.src='data:image/webp;base64,'+sources.get(id).bytes;
    await im.decode();
    const c=canvas(H),g=c.getContext('2d',{willReadFrequently:true});
    g.drawImage(im,0,0,W,H);
    return g.getImageData(0,0,W,H).data;
  }
  // Find a left-right path with unit vertical steps inside the overlap.
  function splice(dst,b,level,hard){
    const y0=step*level,mid=overlap/2,R=48,n=2*R+1;
    const dirs=new Int8Array(W*n),path=new Uint16Array(W);
    let prev=new Float64Array(n),cur=new Float64Array(n);
    function difference(x,y){
      const k=(y*W+x)*4,j=k+y0*W*4;
      return (Math.abs(dst[j]-b[k])+Math.abs(dst[j+1]-b[k+1])+Math.abs(dst[j+2]-b[k+2]))/3;
    }
    if(hard)path.fill(mid);
    else{
      for(let x=0;x<W;x++){
        for(let i=0;i<n;i++){
          let v=prev[i],p=0;
          if(i&&prev[i-1]+1.5<v){v=prev[i-1]+1.5;p=-1}
          if(i+1<n&&prev[i+1]+1.5<v){v=prev[i+1]+1.5;p=1}
          dirs[x*n+i]=p;
          const y=i+mid-R;
          cur[i]=v+difference(x,y)+.25*(difference(x,y-3)+difference(x,y+3))+4*((i-R)/R)**2;
        }
        [prev,cur]=[cur,prev];
      }
      let j=prev.indexOf(Math.min(...prev));
      for(let x=W-1;x>=0;x--){path[x]=j+mid-R;j+=dirs[x*n+j]}
    }
    let cost=0,center=0;
    for(let x=0;x<W;x++){cost+=difference(x,path[x]);center+=path[x]}
    for(let y=0;y<overlap;y++){
      for(let x=0;x<W;x++){
        const d=y-path[x];
        if(d<(hard?0:-12))continue;
        const k=(y*W+x)*4,j=k+y0*W*4;
        const a=hard?1:Math.min(1,(d+12)/24),w=a*a*(3-2*a);
        for(let c=0;c<3;c++)dst[j+c]+=(b[k+c]-dst[j+c])*w;
      }
    }
    dst.set(b.subarray(overlap*W*4),(y0+overlap)*W*4);
    return {boundary:y0+center/W,rgbDifference:cost/W};
  }
  function run(text,seed,mode='seam',edit={}){
    if(!['vector','seam','unconditioned','hard'].includes(mode))throw Error('Unknown scenery mode');
    const p=base.run(text,seed,'predicted',edit);
    const s=mode==='unconditioned'?land.infer('',seed):p.setting;
    p.scenery={mode,path:mode==='vector'?[]:choose(s,edit.sceneSeed??seed,edit)};
    return p;
  }
  async function draw(p){
    const s=p.scenery;
    if(s.path.length){
      const strips=await Promise.all(s.path.map(b=>decode(b.id)));
      const c=canvas(W),g=c.getContext('2d'),pic=g.createImageData(W,W);
      pic.data.set(strips[0]);
      s.seams=[1,2].map(i=>splice(pic.data,strips[i],i,s.mode==='hard'));
      g.putImageData(pic,0,0);layers.set(p.setting,c);
    }
    try{return await base.draw(p)}
    finally{layers.delete(p.setting)}
  }
  return {...base,run,draw};
}
