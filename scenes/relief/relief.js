// Local appearance operators. No class rules. Keep the input warp and opacity.
const reliefMaps=new WeakMap();
function reliefModel(db,engine,solver,rig,land){
  const base=surfaceModel(db,engine,solver,rig,land);
  // Exploratory policy. Bind one adjacent color adjective after planning.
  // Use the existing vocabulary and fall back for repeats or unsupported forms.
  const lex={...engine.lex,...db.model.lex};
  function stable(text,seed,opts){
    const hits=[];
    const tokens=[...text.matchAll(/[A-Za-z]+/g)];
    for(let i=0;i<tokens.length-1;i++){
      const color=tokens[i][0].toLowerCase();
      if(!Object.hasOwn(engine.colors,color))continue;
      const first=tokens[i+1].index;
      if(!/^\s+$/.test(text.slice(tokens[i].index+color.length,first)))continue;
      for(let n=Math.min(4,tokens.length-i-1);n>0;n--){
        const term=tokens.slice(i+1,i+1+n).map(t=>t[0].toLowerCase()).join(' ');
        if(!Object.hasOwn(lex,term))continue;
        const article=/^[aeiou]/.test(term)?'an ':'a ';
        const prefix=text.slice(0,tokens[i].index).replace(/\ban?\s+$/i,s=>
          s[0]==='A'?'A'+article.slice(1):article);
        hits.push({color,name:lex[term],content:prefix+text.slice(first)});
        break;
      }
    }
    if(hits.length!==1)return;
    const h=hits[0],p=base.run(h.content,seed,'directed',opts);
    const indices=p.objects.map((o,i)=>o.name===h.name?i:-1).filter(i=>i>=0);
    if(indices.length!==1)return;
    const index=indices[0],o=p.objects[index];
    if(!o.form||o.modifiers||!p.paintProgram?.selected.includes(index))return;
    o.color=h.color;
    p.colorBinding={...h,index};
    return p;
  }
  function run(text,seed,mode='joint',opts={}){
    if(!['directed','tone','grain','relief','joint','stable'].includes(mode))throw Error('Unknown finish');
    const p=(mode==='stable'&&stable(text,seed,opts))||base.run(text,seed,'directed',opts);
    const mix=(s)=>Math.min(2,Math.max(0,s??1));
    p.finish={mode,tone:['tone','joint','stable'].includes(mode),
      grain:['grain','joint','stable'].includes(mode)?mix(opts.grain):0,
      relief:['relief','joint','stable'].includes(mode)?mix(opts.relief):0,layers:{}};
    return p;
  }
  return {...base,run,normals:p=>reliefMaps.get(p)};
}

// Separable square filter with zero outside the crop. Two passes give tent weights.
function softField(a,r){
  const w=256,n=w*w,b=new Float32Array(n),c=new Float32Array(n);
  const d=1/(2*r+1);
  for(let i=0;i<w;i++){
    let v=0;
    for(let j=-r;j<w;j++){
      if(j+r<w)v+=a[w*i+j+r];
      if(j>r)v-=a[w*i+j-r-1];
      if(j>=0)b[w*i+j]=v*d;
    }
  }
  for(let i=0;i<w;i++){
    let v=0;
    for(let j=-r;j<w;j++){
      if(j+r<w)v+=b[i+w*(j+r)];
      if(j>r)v-=b[i+w*(j-r-1)];
      if(j>=0)c[i+w*j]=v*d;
    }
  }
  return c;
}

// Bandpass luminance only, before warping. Subtract high frequencies already in
// the synthesis to avoid sharpening a seam twice. Normalize by in-mask support.
function recoverBand(rgba,anchor,amount){
  const a=rgba.data,b=anchor.data,n=a.length/4;
  const weight=new Float32Array(n),error=new Float32Array(n);
  for(let i=0;i<n;i++){
    const k=4*i;
    weight[i]=Math.min(a[k+3],b[k+3])/255;
    error[i]=weight[i]*((b[k]-a[k])+2*(b[k+1]-a[k+1])+(b[k+2]-a[k+2]))*.25;
  }
  const field=softField(error,3),support=softField(weight,3);
  let count=0,sq=0;
  for(let i=0;i<n;i++)if(weight[i]>.65&&support[i]>.45){
    const detail=error[i]/weight[i]-field[i]/support[i];
    const change=amount*52*Math.tanh(detail/52)*weight[i];
    sq+=change*change;count++;
    for(let j=0;j<3;j++)a[4*i+j]+=change;
  }
  return Math.sqrt(sq/Math.max(count,1));
}

function finishLayer(p,index,flip,pixels,luma,color,ctx){
  const f=p.finish,info=f.layers[index]??={};
  const n=65536,mask=new Float32Array(n),hist=new Uint32Array(256);
  let mass=0,hash=2166136261;
  for(let i=0;i<n;i++){
    const a=pixels[i*4+3];
    mask[i]=a/255;
    hist[Math.round(luma[i])]+=a;mass+=a;
    hash=Math.imul(hash^a,16777619);
  }
  info.alpha=(hash>>>0).toString(16);
  if(!mass)return;
  // Fit a piecewise tone curve to this view. Preserve black or white accents
  // even for a saturated target, without stretching narrow histograms to full range.
  if(f.tone&&color){
    function quantile(q){
      let s=0;
      for(let i=0;i<256;i++)if((s+=hist[i])>=mass*q)return i;
    }
    const [lo,mid,hi]=info.levels=[.04,.50,.96].map(quantile);
    for(let i=0;i<n;i++)if(mask[i]){
      const v=luma[i]-mid;
      const t=Math.min(1,Math.abs(v)/(v<0?Math.max(56,mid-lo):Math.max(56,hi-mid)));
      const a=t*(.38+.50*t);
      for(let j=0;j<3;j++){
        const c=color[j];
        pixels[4*i+j]=v<0?c-a*(c-7):c+a*(250-c);
      }
    }
  }
  if(!f.relief)return;
  // A pseudo-height is a weighted integral of coverage over length scales.
  // Unlike a distance cone, it has no creases along the medial axis.
  const height=new Float32Array(n);
  for(const r of [3,10,27,52]){
    const field=softField(softField(mask,r),r);
    for(let i=0;i<n;i++)height[i]+=.72*r*field[i];
  }
  const map=index===p.paintProgram.selected[0]?ctx.createImageData(256,256):null;
  const w=p.world,sign=(w.source[0]<512?-1:1)*(flip?-1:1);
  const gain=f.relief*w.intensity*(w.time==='cloud'?.36:1);
  let work=0;
  for(let i=0;i<n;i++)if(mask[i]){
    const x=i%256,y=i>>8;
    const u=.5*((x?height[i-1]:0)-(x<255?height[i+1]:0));
    const v=.5*((y?height[i-256]:0)-(y<255?height[i+256]:0));
    const z=1/Math.sqrt(1+u*u+v*v);
    const nx=u*z,ny=v*z;
    const diffuse=Math.max(0,.64*sign*nx-.51*ny+.575*z);
    const spec=Math.pow(Math.max(0,.36*sign*nx-.288*ny+.887*z),28);
    const delta=gain*(diffuse-.575);
    for(let j=0;j<3;j++){
      const k=4*i+j,b=pixels[k];
      pixels[k]=b+delta*(.32*b+17)+gain*spec*.17*(255-b);
      work+=mask[i]*Math.abs(pixels[k]-b);
    }
    if(map){
      const k=4*(y*256+(flip?255-x:x));
      map.data[k]=127.5*(1+(flip?-nx:nx));map.data[k+1]=127.5*(1+ny);
      map.data[k+2]=127.5*(1+z);map.data[k+3]=pixels[i*4+3];
    }
  }
  info.lightMAE=work*255/(3*mass);
  if(map)reliefMaps.set(p,map);
}
