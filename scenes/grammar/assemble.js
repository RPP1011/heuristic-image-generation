// A single clause moves a color block and all of its higher-resolution children.
// The surface decoder sees only this new program, never the target's RGB.
function assembleModel(db,engine,solver,rig,land){
  const {geometry,shapes,fit,glyphs}=db, rule=contourRules();
  const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
  const encoded=b=>btoa(String.fromCharCode(...b));
  const cache=new Map();
  function source(key){
    if(!cache.has(key)){
      const p=glyphs.programs[key];
      cache.set(key,{book:p.book,colors:bytes(p.colors),stream:bytes(p.stream)});
    }
    return cache.get(key);
  }
  function place(shape,name,key,edit){
    const mode=edit.assignment||'grammar';
    const {grid,parents,near}=rule.select(shape,geometry[name],fit,mode,key,edit);
    const book=source(near).book;
    const colors=new Uint8Array(768),stream=new Uint8Array(4377);
    const which=(x,y)=>Math.min(3,Math.floor(x/4))+4*Math.min(3,Math.floor(y/4));
    const shifted=(xy,delta,n)=>Math.min(n-1,Math.max(0,xy+delta));
    // Blend low-frequency color across one cell on either side of a seam.
    for(let y=0;y<16;y++)for(let x=0;x<16;x++){
      const i=3*(y*16+x);
      const rgb=[0,0,0];
      for(const [u,v,w] of [[0,0,.6],[1,0,.1],[-1,0,.1],[0,1,.1],[0,-1,.1]]){
        const r=grid[which(Math.max(0,x+u),Math.max(0,y+v))];
        const pick=source(r.key);
        const j=3*(16*shifted(y,r.dy,16)+shifted(x,r.dx,16));
        for(let k=0;k<3;k++)rgb[k]+=w*pick.colors[j+k];
      }
      for(let k=0;k<3;k++)colors[i+k]=Math.round(rgb[k]);
    }
    let base=0;
    for(const n of [9,17,33]){
      const scale=(n-1)/16;
      for(let y=0;y<n;y++)for(let x=0;x<n;x++){
        const r=grid[which(x/scale,y/scale)];
        const i=3*(base+y*n+x);
        const j=3*(base+shifted(y,scale*r.dy,n)*n+shifted(x,scale*r.dx,n));
        const p=source(r.key);
        if(p.book!==book)throw Error('Incompatible patterns');
        stream.set(p.stream.subarray(j,j+3),i);
      }
      base+=n*n;
    }
    const tiles=grid.map(r=>({key:r.key,dx:r.dx,dy:r.dy,area:Math.round(16*r.f[8]),cost:+r.score.toFixed(4)}));
    const uses={};
    for(const r of tiles)if(r.area)uses[r.key]=(uses[r.key]||0)+r.area;
    return {book,colors:encoded(colors),stream:encoded(stream),
      placement:{mode,shape:shape.id,near,parents,tiles,uses}};
  }
  const catalog={},bank={},materials={};
  for(const [name,group] of Object.entries(shapes)){
    const records=group.map(s=>({key:s.id}));
    catalog[name]={typical:records,contrast:records};
    for(const s of group){
      bank[s.id]=s;
      materials[s.id]={matches:geometry[name].flatMap(r=>r.sources.map(source=>({source})))};
    }
  }
  const setup={...db,views:{catalog,bank,materials},place};
  const linked=glyphModel(setup,engine,solver,rig,land);
  const native=db.views?glyphModel(db,engine,solver,rig,land):null;
  const variants=['nearest','local','fixed','grammar'];
  function run(text,seed,mode='grammar',edit={}){
    if(mode==='native'&&native){
      const p=native.run(text,seed,'sample',edit);p.assignment=mode;return p;
    }
    if(!variants.includes(mode))throw Error('Unknown assignment');
    const p=linked.run(text,seed,'sample',edit);
    p.assignment=mode;
    p.paint.assignment=mode;
    p.paint.cohesion=edit.cohesion??.23;
    return p;
  }
  function draw(plan){
    return (plan.assignment==='native'?native:linked).draw(plan);
  }
  return {run,draw,place,linked,native,models:linked.models,banks:linked.banks,
    synth:linked.synth};
}
