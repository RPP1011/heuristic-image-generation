// A layer is a list of closed paths. Interior rings use even-odd filling.
function levelRenderer(bank,palettes,colors,photos=null){
  function path(c,lines){
    c.beginPath();
    for(const p of lines){
      c.moveTo(p[0],p[1]);
      for(let i=2;i<p.length;i+=2)c.lineTo(p[i],p[i+1]);
      c.closePath();
    }
  }
  function scramble(c,key){
    // Keep alpha and the exact multiset of RGB triples among opaque pixels.
    // Shuffle the order of 16 px blocks, retaining local order within each block.
    const bitmap=c.getImageData(0,0,256,256),data=bitmap.data;
    const blocks=[],slots=[];
    for(let v=0;v<256;v+=16)for(let u=0;u<256;u+=16){
      const b=[];
      for(let y=v;y<v+16;y++)for(let x=u;x<u+16;x++){
        const k=4*(x+256*y);
        if(data[k+3]===255){b.push(k);slots.push(k)}
      }
      if(b.length)blocks.push(b);
    }
    let state=key^0x74986431;
    for(let j=blocks.length-1;j>0;j--){
      state=(Math.imul(state,1664525)+1013904223)>>>0;
      const i=state%(j+1);
      [blocks[i],blocks[j]]=[blocks[j],blocks[i]];
    }
    const buffer=data.slice();
    let n=0;
    for(const b of blocks)for(const k of b){
      const j=slots[n++];
      for(let i=0;i<3;i++)data[j+i]=buffer[k+i];
    }
    if(n!==slots.length)throw Error('Missing pixels in permutation');
    c.putImageData(bitmap,0,0);
  }
  function ramp(name,mode,n){
    const cls=palettes.classes[name];
    const out=[];
    for(let i=0;i<n;i++){
      const from=i*12/n,to=(i+1)*12/n;
      const rgb=[0,0,0];
      for(let b=from;b<to;b++){
        for(let j=0;j<3;j++)rgb[j]+=(mode==='gray'?cls.value[b]:cls.colors[b][j])/(to-from);
      }
      out.push(rgb.map(x=>Math.round(x)));
    }
    return out;
  }
  async function raster(c,plan,index,src){
    const o=plan.objects[index],mode=plan.rendering;
    const {bands,palette}=o.levels;
    c.save();
    c.translate(.5,.5);
    path(c,src.levels[0]);
    c.clip('evenodd');
    if(mode==='photo'){
      if(!photos)throw Error('No RGB reference bank');
      const img=new Image();
      const view=photos[o.name][o.form.view];
      if(view.id!==src.id)throw Error('Source mismatch');
      img.src='data:image/webp;base64,'+view.texture;
      await img.decode();
      c.fillStyle='#7f7f7f';c.fillRect(-1,-1,258,258);
      c.drawImage(img,-.5,-.5);
    }else{
      for(let b=0;b<bands;b++){
        c.fillStyle='rgb('+palette[b].join(',')+')';
        if(!b)c.fillRect(-1,-1,258,258);
        else{path(c,src.levels[b*12/bands]);c.fill('evenodd')}
      }
    }
    c.restore();
    if(mode==='scrambled')scramble(c,o.key);
  }
  const forms=formModel(bank,colors,raster);
  function apply(plan,mode='color',edit={}){
    const levels={mask:1,two:2,gray:12,color:12,scrambled:12,photo:12};
    if(!Object.hasOwn(levels,mode))throw Error('Unknown rendering');
    forms.apply(plan,'morph',edit);
    plan.rendering=mode;
    let first=true;
    for(const o of plan.objects){
      if(!o.form)continue;
      // The mask diagnostic is a single dark fill. Two-tone and fuller
      // versions differ in how many ranks of the same class ramp they use.
      const bands=mode==='color'&&edit.bands?edit.bands:levels[mode];
      if(![1,2,3,4,6,12].includes(bands))throw Error('Unsupported band count');
      const src=bank[o.name][o.form.view];
      const key=first&&edit.palette?edit.palette:o.name;
      const palette=mode==='mask'?[[27,42,55]]:mode==='photo'?[]:ramp(key,mode,bands);
      if(mode==='mask')o.form.mode='mask';
      o.levels={bands:mode==='photo'?0:bands,palette,key,examples:palettes.classes[key].count,
        vertices:src.levels.reduce((total,lines,j)=>total+(j===0||(mode!=='photo'&&j%(12/bands)===0)?
          lines.reduce((s,p)=>s+p.length/2,0):0),0)};
      first=false;
    }
    return plan;
  }
  return {apply,layer:forms.layer,inspect:(c,plan,i)=>{
    const o=plan.objects[i];return raster(c,plan,i,bank[o.name][o.form.view]);
  }};
}
if(typeof module!=='undefined')module.exports=levelRenderer;
