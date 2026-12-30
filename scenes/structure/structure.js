// Part assignments are computed at render time. The atlas contains no validation masks.
function structureModel(db,engine,solver,rig,land){
  const native=glyphModel(db,engine,solver,rig,land);
  const catalog={...db.views.catalog},bank={...db.views.bank},materials={...db.views.materials};
  for(const [name,group] of Object.entries(db.structures)){
    const refs=group.map(s=>({key:s.id}));
    catalog[name]={typical:refs,contrast:refs};
    for(const q of group){
      bank[q.id]=q;materials[q.id]={matches:q.ids.map(source=>({source}))};
    }
  }
  const mixed=glyphModel({...db,views:{catalog,bank,materials}},engine,solver,rig,land);
  const model=mixed.models.contrast;
  const ordinary=model.forms.layer;
  function random(seed,k){
    let n=seed^Math.imul(k+47,0x9e3779b9);
    n=Math.imul(n^(n>>>16),0x7feb352d);
    n=Math.imul(n^(n>>>15),0x846ca68b);
    return ((n^(n>>>16))>>>0)/4294967296;
  }
  function assign(src,key,mode,opts={}){
    const source=mode==='annotated'?'annotated':'predicted';
    const map=src[source],choices=[],uses={};
    for(const r of map.rows){
      const scores=r.costs.map((v,i)=>v+(opts.variation??.19)*random(key,4*r.id+i));
      let slot=mode==='whole'?0:scores.indexOf(Math.min(...scores));
      if(opts.part===r.name&&Number.isInteger(opts.slot)&&opts.slot>=0&&opts.slot<4)slot=opts.slot;
      const color=opts.part===r.name&&Object.hasOwn(engine.colors,opts.tint)?opts.tint:(opts.tints?.[r.name]||null);
      const donor=src.ids[slot];
      uses[donor]=(uses[donor]||0)+r.area;
      choices.push({...r,slot,donor,color});
    }
    return {layout:src.id,source,uses,choices};
  }
  async function read(bytes,type,width=256){
    const im=new Image();
    im.src='data:image/'+type+';base64,'+bytes;await im.decode();
    const c=document.createElement('canvas');c.width=width;c.height=256;
    const g=c.getContext('2d');g.drawImage(im,0,0);
    return g.getImageData(0,0,width,256).data;
  }
  async function synth(src,key,mode,opts={}){
    const trace=assign(src,key,mode,opts);
    const map=src[trace.source];
    const [alpha,label,rgb]=await Promise.all([read(src.alpha,'png'),read(map.labels,'png'),
      read(mode==='whole'||mode==='blind'?src.whole:map.strip,'webp',1024)]);
    const lookup=new Map(trace.choices.map(r=>[r.id,r]));
    const pixels=alpha.slice(),regions=new Uint8ClampedArray(256*256*4);
    for(let i=0;i<65536;i++){
      const offset=4*i,r=lookup.get(label[offset])||trace.choices[0];
      const j=4*((i>>8)*1024+r.slot*256+(i&255));
      const color=engine.colors[r.color];
      const lum=(rgb[j]+2*rgb[j+1]+rgb[j+2])/4;
      for(let k=0;k<3;k++){
        pixels[offset+k]=color?color[k]+.6*(lum-128):rgb[j+k];
        regions[offset+k]=[28,88,132][k]+Math.round(108*random(r.id,k));
      }
      regions[offset+3]=alpha[offset+3];
    }
    return {pixels,regions,label,trace};
  }
  const partForm=formModel(model.shapes,engine.colors,async(ctx,p,i,src)=>{
    const o=p.objects[i],{pixels,trace}=await synth(src,o.key,p.assignment,i===p.focus?p.options:{variation:p.options.variation});
    o.parts=trace;
    ctx.putImageData(new ImageData(pixels,256,256),0,0);
  });
  model.forms.layer=(p,i)=>Object.hasOwn(db.structures,p.objects[i].name)?partForm.layer(p,i):ordinary(p,i);
  model.draw=compositor(null,figure,land.paint,model.forms.layer);
  function run(text,seed,mode='predicted',edit={}){
    if(!['native','whole','blind','predicted','annotated'].includes(mode))throw Error('Bad mode');
    const renderer=mode==='native'?native:mixed;
    // A terminal 'with red wheels and a blue saddle' clause binds to the
    // first supported foreground object. Keep the scene seed unchanged.
    const vocab=new Set(Object.values(db.structures).flat().flatMap(s=>s.annotated.rows.map(r=>r.name)));
    const tokens=text.toLowerCase().replace(/[.!?]+$/,'').split(/\s+with\s+/);
    const tints={};
    if(tokens.length>1){
      const terms=tokens.at(-1).split(/\s+and\s+/).map(a=>a.replace(/^an? /,'').split(/\s+/));
      for(const [color,...rest] of terms){
        const singular=rest.join('_').replace(/s$/,'');
        const part=vocab.has(rest.join('_'))?rest.join('_'):singular;
        if(Object.hasOwn(engine.colors,color)&&vocab.has(part))tints[part]=color;
      }
      if(Object.keys(tints).length===terms.length)text=tokens.slice(0,-1).join(' with ');
      else for(const k of Object.keys(tints))delete tints[k];
    }
    const p=renderer.run(text,seed,'sample',{...edit,variation:.42});
    p.assignment=mode;
    p.focus=p.objects.findIndex(o=>o.form&&Object.hasOwn(db.structures,o.name));
    p.options={variation:edit.variation??.19,slot:edit.slot,part:edit.part,tint:edit.tint};
    p.options.tints=tints;
    return p;
  }
  const draw=p=>(p.assignment==='native'?native:mixed).draw(p);
  return {run,draw,synth,native,mixed,assign};
}
