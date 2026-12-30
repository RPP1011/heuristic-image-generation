// Photometric controls share one mask and one inverse deformation.
function surfaceRenderer(engine, bank, model) {
  const unpack=s=>Uint8Array.from(atob(s),x=>x.charCodeAt(0));
  const clip=(x,n)=>Math.min(n,Math.max(0,x));
  function at(image,x,y,w,c=0,stride=1){
    x=clip(x,w-1); y=clip(y,w-1);
    const i=x|0,j=y|0,dy=y-j,dx=x-i;
    const p=(j*w+i)*stride+c,q=p+(i<w-1?stride:0),r=j<w-1?w*stride:0;
    return (1-dy)*((1-dx)*image[p]+dx*image[q])+dy*((1-dx)*image[p+r]+dx*image[q+r]);
  }
  function estimate(low,d,x,y,out,buf){
    let mean=0;
    for(let i=0;i<16;i++){
      const k=clip(y/2+(i>>2)-1,d-1)*d+clip(x/2+(i&3)-1,d-1);
      buf[i]=low[k];mean+=buf[i]/16;
    }
    const dx=buf[2]+buf[6]+buf[10]+buf[14]-buf[1]-buf[5]-buf[9]-buf[13];
    const dy=buf[8]+buf[9]+buf[10]+buf[11]-buf[4]-buf[5]-buf[6]-buf[7];
    const key=dx*dx+dy*dy<1600?8:(Math.round(Math.atan2(dy,dx)*8/Math.PI)+8)%8;
    const filter=model.filters[key];
    out.fill(0);
    for(let i=0;i<16;i++)for(let j=0;j<16;j++)out[j]+=(buf[i]-mean)*filter[i][j];
  }
  function decode(id,mode){
    const field=model.fields[id], base=unpack(field.base);
    let low=new Float32Array(1024);
    for(let i=0;i<1024;i++)low[i]=base[i*3]*.299+base[i*3+1]*.587+base[i*3+2]*.114;
    const patch=new Float32Array(16),buf=new Float32Array(16);
    const coded=mode==='coded'||mode==='scramble';
    for(let d=64,level=0;d<=256;d*=2,level++){
      const codes=coded?unpack(field.detail[level]):null;
      const high=new Float32Array(d*d);
      for(let y=0;y<d;y+=4)for(let x=0;x<d;x+=4){
        const k=(y*d/16+x/4)*2;
        if(mode==='predict')estimate(low,d/2,x,y,patch,buf);
        if(coded){
          const atom=model.atoms[codes[k]];
          for(let j=0;j<16;j++)patch[j]=atom[j]*codes[k+1]/2;
        }
        for(let j=0;j<16;j++){
          const xx=x+(j&3),yy=y+(j>>2);
          const v=at(low,xx*.5-.25,yy*.5-.25,d/2);
          const ref=mode==='scramble'?15-j:j;
          high[yy*d+xx]=v+patch[ref];
        }
      }
      low=high;
    }
    const rgb=new Uint8ClampedArray(256*256*3);
    for(let y=0;y<256;y++)for(let x=0;x<256;x++){
      const u=(x+.5)/8-.5,v=(y+.5)/8-.5,i=y*256+x;
      const r=at(base,u,v,32,0,3),g=at(base,u,v,32,1,3),b=at(base,u,v,32,2,3);
      const delta=mode==='coarse'?0:low[i]-(r*.299+g*.587+b*.114);
      rgb[i*3]=r+delta;rgb[i*3+1]=g+delta;rgb[i*3+2]=b+delta;
    }
    return rgb;
  }
  function paint(data,offX,offY,a,mode){
    const [left,top,w,h]=a.box, joint=a.split+a.joint*Math.min(a.split,191-a.split);
    const tex=a.ids.map(id=>decode(id,mode)),parts=bank[a.name][a.family].parts;
    const means=[parts[a.a].mean,parts[a.b+2].mean];
    const offset=means[0].map((v,j)=>.16*(means[1][j]-v));
    const color=engine.colors[a.color], mid=means.map(v=>.299*v[0]+.587*v[1]+.114*v[2]);
    const pixels=data.data;
    for(let y=0;y<data.height;y++)for(let x=0;x<data.width;x++){
      const k=(y*data.width+x)*4;
      if(!pixels[k+3])continue;
      let X=191*(x+offX+.5-left)/w;
      if(a.flip)X=191-X;
      const Y=191*(y+offY+.5-top)/h;
      const u=a.axis?Y:X, v=a.axis?X:Y;
      const s=u<joint?u*a.split/joint:a.split+(u-joint)*(191-a.split)/(191-joint);
      const t=95.5+(v-95.5-a.bend*4*u*(191-u)/191/191)/(1+a.taper*(u-95.5)/95.5);
      const xx=((a.axis?t:s)+.5)*256/192-.5,yy=((a.axis?s:t)+.5)*256/192-.5;
      // A narrow transition softens a change of material. All modes use it.
      const f=clip(.5+(s-a.split)/6,1);
      for(let j=0;j<3;j++){
        const first=f<1?at(tex[0],xx,yy,256,j,3):0;
        const last=f>0?at(tex[1],xx,yy,256,j,3):0;
        pixels[k+j]=first*(1-f)+last*f+(1-2*f)*offset[j];
      }
      if(color){
        const l=pixels[k]*.299+pixels[k+1]*.587+pixels[k+2]*.114;
        const shade=Math.min(.88,Math.max(-.92,(l-mid[0]*(1-f)-mid[1]*f)/138));
        for(let j=0;j<3;j++)pixels[k+j]=color[j]+shade*(shade>0?255-color[j]:color[j]);
      }
    }
  }
  async function layer(svg){
    const url=URL.createObjectURL(new Blob([svg],{type:'image/svg+xml'}));
    const img=new Image(),canvas=document.createElement('canvas');
    canvas.width=canvas.height=1024;
    img.src=url;
    try{await img.decode();canvas.getContext('2d',{willReadFrequently:true}).drawImage(img,0,0)}
    finally{URL.revokeObjectURL(url)}
    return canvas;
  }
  async function render(prompt,seed,mode='predict',changes={}){
    if(!['coarse','coded','scramble','predict','vector'].includes(mode))throw Error('Unknown mode');
    const {svg,program}=engine.compose(prompt,seed,{changes});
    if(mode==='vector')return {canvas:await layer(svg),program};
    const bg=layer(engine.compose(prompt,seed,{changes,backgroundOnly:true}).svg);
    const masks=program.map((a,i)=>layer(engine.compose(prompt,seed,{changes,only:i,blind:true,clear:true}).svg));
    const canvas=await bg,ctx=canvas.getContext('2d');
    for(const [i,a] of program.entries()){
      const m=await masks[i],c=m.getContext('2d');
      const [x,y,w,h]=a.box, l=Math.max(0,Math.floor(x-.15*w)),t=Math.max(0,Math.floor(y-.15*h));
      const cut=c.getImageData(l,t,Math.min(1024-l,Math.ceil(w*1.3+2)),Math.min(1024-t,Math.ceil(h*1.3+2)));
      paint(cut,l,t,a,mode);c.putImageData(cut,l,t);
      ctx.drawImage(m,0,0);
    }
    return {canvas,program};
  }
  // Transparent canonical sprite for the relation planner. No background or shadow.
  async function object(label,seed){
    const spec=engine.compose(label,seed,{blind:true,clear:true});
    if(spec.program.length!==1)throw Error('Expected one subject');
    const a=spec.program[0],canvas=await layer(spec.svg),c=canvas.getContext('2d');
    const cut=c.getImageData(0,0,1024,1024);
    paint(cut,0,0,a,'coded');c.putImageData(cut,0,0);
    return {canvas,a};
  }
  return {render,decode,object};
}
if(typeof module!=='undefined')module.exports=surfaceRenderer;
