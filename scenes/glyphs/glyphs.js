// Decode a coarse pigment field and a seeded multiscale program of shared atoms.
// No raw photo strip is needed except in the explicit previous-renderer control.
function glyphModel(db,engine,solver,rig,land){
  const runner=interactionModel(db,engine,solver,rig,land);
  const model=runner.models.contrast,old=model.forms.layer;
  const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
  const banks=db.glyphs.book.map(d=>new Int8Array(bytes(d.atoms).buffer));
  const win=Array.from({length:8},(_,j)=>Math.sin(Math.PI*(j+.5)/8)**2);
  function random(seed){
    let x=seed>>>0;
    return ()=>{
      x=(x+0x9e3779b9)>>>0;
      let y=Math.imul(x^(x>>>16),0x7feb352d);
      y=Math.imul(y^(y>>>15),0x846ca68b);
      return ((y^(y>>>16))>>>0)/4294967296;
    };
  }
  function enlarge(a,n){
    const m=2*n,out=new Float32Array(m*m);
    for(let y=0;y<m;y++){
      const Y=Math.max(0,(y-.5)*.5),j=Math.floor(Y),h=Math.min(j+1,n-1),v=Y-j;
      for(let x=0;x<m;x++){
        const X=Math.max(0,(x-.5)*.5),i=Math.floor(X),k=Math.min(i+1,n-1),t=X-i;
        out[y*m+x]=(1-v)*((1-t)*a[n*j+i]+t*a[n*j+k])+v*((1-t)*a[n*h+i]+t*a[n*h+k]);
      }
    }
    return out;
  }
  async function synth(src,name,view,key,mode,edit={}){
    const meta=db.place?db.place(src,name,key,edit):db.glyphs.programs[src.id],book=db.glyphs.book[meta.book],atoms=banks[meta.book];
    const paint=bytes(meta.colors),stream=bytes(meta.stream);
    const rand=random((key^Math.imul(+src.id.slice(3),3266489917))>>>0);
    const {alpha}=await model.forms.inputs(src,name,view,[]);
    const channels=Array.from({length:3},(_,i)=>Float32Array.from({length:256},(_,j)=>paint[3*j+i]));
    let patches=0,changed=0,base=0,residual=new Float32Array(256);
    const hist=new Uint16Array(book.n),gain=edit.gain??1,variation=edit.variation??.42;
    const limit=mode==='tone'?16:(edit.limit??128);
    for(const size of [32,64,128]){
      residual=enlarge(residual,size/2);
      const n=size/4+1;
      const ids=Array.from({length:n*n},(_,i)=>stream[3*(i+base)]);
      if(mode==='shuffle'){
        // Permute only live positions within the same scale. Keep amplitudes fixed.
        const ix=ids.map((_,i)=>i).filter(i=>stream[3*(i+base)+1]);
        for(let i=ix.length-1;i>0;i--){
          const a=ix[i],b=ix[Math.floor(rand()*(i+1))];
          [ids[a],ids[b]]=[ids[b],ids[a]];
        }
      }
      if(size<=limit)for(let j=0;j<n;j++)for(let i=0;i<n;i++){
        const tick=j*n+i,pos=3*(base+tick),amp=stream[pos+1]/2;
        if(!amp)continue;
        let id=ids[tick];
        if(mode==='sample'&&rand()<variation*(size===32?.25:size===64?.65:1)){
          const neighbors=book.near[id];
          id=rand()<.32?stream[pos+2]:neighbors[1+Math.floor(rand()*(neighbors.length-1))];
        }
        if(mode==='primary')id=stream[pos+2];
        patches++;changed+=+(id!==stream[pos]);hist[id]++;
        for(let u=0;u<8;u++){
          const y=j*4+u-4;
          if(y<0||y>=size)continue;
          const weight=win[u]*amp*gain/32;
          for(let v=0;v<8;v++){
            const x=i*4+v-4;
            if(x>=0&&x<size)residual[y*size+x]+=weight*win[v]*atoms[64*id+8*u+v];
          }
        }
      }
      base+=n*n;
    }
    if(3*base!==stream.length)throw Error('Invalid glyph stream');
    residual=enlarge(residual,128);
    const out=alpha.slice();
    for(let i=0;i<3;i++){
      let v=channels[i];
      for(let n=16;n<=128;n*=2)v=enlarge(v,n);
      for(let j=0;j<v.length;j++)out[4*j+i]=v[j]+residual[j];
    }
    const frequent=Array.from(hist,(count,id)=>({id,count})).filter(x=>x.count)
        .sort((a,b)=>b.count-a.count);
    return {data:out,trace:{placement:meta.placement,book:meta.book,mode,limit,gain,variation,patches,changed,
      distinct:frequent.length,frequent:frequent.slice(0,8)}};
  }
  const tiled=formModel(model.shapes,engine.colors,async (ctx,plan,i,src)=>{
    const o=plan.objects[i];
    const {data,trace}=await synth(src,o.name,o.form.view,o.key,plan.medium,plan.paint);
    o.glyph=trace;
    ctx.putImageData(new ImageData(data,256,256),0,0);
  });
  model.forms.layer=(p,i)=>p.medium==='photo'?old(p,i):tiled.layer(p,i);
  model.draw=compositor(null,figure,land.paint,model.forms.layer);
  function run(text,seed,mode='sample',edit={}){
    if(!['photo','tone','shuffle','vote','sample','primary'].includes(mode))throw Error('Unknown surface');
    if(mode==='photo'&&!db.photo)throw Error('Photo control requires the study build');
    const p=runner.run(text,seed,'snap',edit);
    p.medium=mode;
    p.paint={gain:edit.gain??1,limit:edit.limit??128,variation:edit.variation??.42};
    return p;
  }
  return {run,draw:runner.draw,models:runner.models,synth,banks};
}
