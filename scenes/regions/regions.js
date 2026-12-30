// Apply one appearance program inside the existing deformation and camera.
function regionModel(db,engine,solver,rig,land){
  const layers=new WeakMap(),preview=new WeakMap();
  function replace(p,i,args){
    const saved=layers.get(p)?.get(i);
    if(!saved)return null;
    const o=p.objects[i];
    o.regions=saved.info;
    o.ids=saved.ids;
    delete o.parts;delete o.glyph;
    return {canvas:saved.canvas,args:args(o.box)};
  }
  const base=supportModel({...db,furnitureLayer:replace},engine,solver,rig,land);
  const shapes=base.mixed.models.contrast.shapes;
  const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
  const vocab=db.regions.patterns.map(s=>new Int8Array(bytes(s).buffer));
  function canvas(n){const c=document.createElement('canvas');c.width=c.height=n;return c}
  async function decode(data,type){
    const im=new Image();im.src='data:image/'+type+';base64,'+data;await im.decode();return im;
  }
  function run(text,seed,mode='detail',opts={}){
    if(!['contact','grid','regions','detail','remix','source'].includes(mode))throw Error('Unknown appearance');
    const p=base.run(text,seed,'contact',opts);
    const selected=p.objects.map((o,i)=>o.form&&!o.pose&&o.fabric===undefined?i:-1).filter(i=>i>=0);
    p.paintProgram={mode,selected,strength:opts.strength??1,slot:opts.donor??0,
      zone:opts.zone??null,ink:opts.ink??null};
    // Reuse the optional post-layout hook from the furniture experiment.
    p.furniture={enabled:mode!=='contact'&&selected.length>0};
    return p;
  }
  const renderer=formModel(shapes,engine.colors,async(g,p,i,src)=>{
    const o=p.objects[i],op=p.paintProgram,mode=op.mode;
    const r=db.regions.items[src.id],n=144;
    const [shape,label]=await Promise.all([decode(src.alpha,'png'),decode(r.labels,'png')]);
    const map=canvas(n),ctx=map.getContext('2d',{willReadFrequently:true});
    ctx.drawImage(label,0,0);
    const z=ctx.getImageData(0,0,n,n),pixels=z.data,ids=new Uint16Array(n*n);
    const colors=bytes(mode==='grid'?r.grid:r.palette);
    const gain=bytes(r.gain),codes=bytes(r.codes),dictionary=vocab[r.fold];
    const small=canvas(n),flat=small.getContext('2d');
    const surface=flat.createImageData(n,n),data=surface.data;
    const highlighted=op.selected[0]===i?op.zone:null;
    const use=new Set([r.sources[0]]);
    const remix=mode==='remix',fine=mode==='detail'||remix;
    // Transfer regional chroma more strongly than value to preserve structural edges.
    const donor=1+((o.key>>>5)&1),pitch=r.count+1;
    if(remix)use.add(r.sources[donor]);
    function lum(j){return (colors[j]+2*colors[j+1]+colors[j+2])*.25}
    for(let t=0;t<n*n;t++){
      const x=t%n,y=(t/n)|0,s=4*t;
      const block=((y/6)|0)*24+((x/6)|0);
      const id=ids[t]=pixels[s]+256*pixels[s+1];
      if(!id){pixels[s+3]=0;continue}
      const k=mode==='grid'?block+1:id;
      const edit=highlighted===id&&(mode==='regions'||fine);
      const slot=edit?op.slot:0;
      if(slot)use.add(r.sources[slot]);
      const c=(codes[2*block]+256*codes[2*block+1])*36+(y%6)*6+x%6;
      const delta=fine?op.strength*(2*gain[block])*dictionary[c]/127:0;
      const src=3*(k+slot*pitch),dst=3*(k+donor*pitch);
      const offset=remix&&!edit?lum(dst)-lum(src):0;
      for(let j=0;j<3;j++){
        const mean=colors[src+j];
        const paint=remix&&!edit?mean+.58*(colors[dst+j]-mean)-.36*offset:mean;
        data[s+j]=(edit&&op.ink?op.ink[j]:paint)+delta;
        pixels[s+j]=edit?[255,90,35][j]:55+((id*[71,139,179][j])%175);
      }
      data[s+3]=255;
    }
    // Supply boundary colors to the bilinear sampler before restoring the native alpha.
    for(let pass=0;pass<2;pass++){
      const old=data.slice();
      for(let t=0;t<n*n;t++)if(old[4*t+3]===0){
        for(let v of [t-1,t+1,t+n,t-n]){
          if(v<0||v>=n*n||Math.abs(v%n-t%n)>1||!old[4*v+3])continue;
          data.set(old.subarray(4*v,4*v+4),4*t);break;
        }
      }
    }
    ctx.putImageData(z,0,0);flat.putImageData(surface,0,0);
    if(mode==='source'){
      const strip=await decode(db.anchors[src.id],'webp');
      g.drawImage(strip,0,0,strip.height,strip.height,0,0,256,256);
    }else g.drawImage(small,0,0,256,256);
    const alpha=canvas(256).getContext('2d');
    alpha.drawImage(shape,0,0,256,256);
    const mask=alpha.getImageData(0,0,256,256).data;
    const rgb=g.getImageData(0,0,256,256);
    for(let j=3;j<mask.length;j+=4)rgb.data[j]=mask[j];
    g.putImageData(rgb,0,0);
    const info={key:src.id,mode,regionCount:r.count,aspect:src.ratio,
      dictionary:fine?r.fold:null,donor:remix?donor:null,zone:highlighted,source:r.sources[0]};
    layers.get(p).set(i,{info,ids:[...use]});
    if(op.selected[0]===i)preview.set(p,{map,ids,info});
  });
  async function draw(p){
    if(p.objects.length&&p.furniture.enabled){
      layers.set(p,new Map());
      await Promise.all(p.paintProgram.selected.map(async i=>{
        const layer=await renderer.layer(p,i);
        layers.get(p).get(i).canvas=layer.canvas;
      }));
    }
    return base.draw(p);
  }
  return {...base,run,draw,preview:p=>preview.get(p)};
}
