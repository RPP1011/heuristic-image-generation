// Browser implementation of read.Decoder, tree.replay.orbit and motion.front.draw.
function unpack(input) {
  const bits = key => Uint8Array.from(atob(input[key]), c => c.charCodeAt(0));
  return {...input, x: new Float64Array(bits('x').buffer), masks: bits('masks'), color: bits('color')};
}
function round(x) {
  const n=Math.floor(x);
  return x-n===0.5 ? n+(n&1) : Math.round(x);
}
function pose(m,t) {
  const k=m.keys, i=Math.max(1,k.findIndex(x=>x[0]>=t)), a=k[i-1], b=k[i];
  return a.slice(1).map((x,j)=>{
    const z=x+(t-a[0])*((b[j+1]-x)/(b[0]-a[0]));
    return j===0 ? z : round(z);
  });
}
function transform(m, state) {
  const points=m.x.slice();
  for(const j of m.order) {
    const [w,c,shift]=m.axes[j], len=Math.hypot(...w), q=state[j+1]/255;
    const a=q*len, co=Math.cos(a), si=Math.sin(a), [x,y,z]=w.map(t=>t/(len||1));
    for(let i=0;i<m.count;i++) {
      if(!m.masks[m.count*j+i])continue;
      const k=3*i,u=points[k]-c[0],v=points[k+1]-c[1],r=points[k+2]-c[2],d=(u*x+v*y+r*z)*(1-co);
      points[k]=c[0]+co*u+si*(y*r-z*v)+x*d+q*shift[0];
      points[k+1]=c[1]+co*v+si*(z*u-x*r)+y*d+q*shift[1];
      points[k+2]=c[2]+co*r+si*(x*v-y*u)+z*d+q*shift[2];
    }
  }
  return points;
}
function render(m,state) {
  const p=transform(m,state), n=128*128, sum=new Float64Array(n*4), e=new Float64Array(n);
  const hits=new Uint32Array(n), mask=new Uint8Array(n), rgb=new Uint8Array(3*n).fill(232);
  const a=state[0]*Math.PI/180, c=Math.cos(a), s=Math.sin(a), scale=1/Math.sqrt(1+.32**2);
  const f=164*m.zoom, radius=m.radius, origin=m.origin;
  const eye=[c,s,.32].map((x,j)=>origin[j]+x*scale*radius*2.3);
  const sep=m.centers.map(v=>Math.hypot(...v.map((x,j)=>x-eye[j])));
  const mean=sep.reduce((a,b)=>a+b)/sep.length, uvz=new Float64Array(3*m.count).fill(NaN);
  let nearest=Infinity,inside=0;
  for(let i=0;i<m.count;i++){
    const k=i*3;
    const x=round((p[k]-origin[0])*128/radius+127.5), y=round((p[k+1]-origin[1])*128/radius+127.5), z=round((p[k+2]-origin[2])*128/radius+127.5);
    if(Math.min(x,y,z)<0 || Math.max(x,y,z)>255) continue;
    const dx=(x-127.5)*radius/128,dy=(y-127.5)*radius/128,dz=(z-127.5)*radius/128;
    const along=c*dx+s*dy, depth=2.3*radius-(along+.32*dz)*scale;
    const u=m.principal[0]+f*(-s*dx+c*dy)/depth, v=m.principal[1]-f*(dz-.32*along)*scale/depth;
    if(depth<=0||u<=-1||u>=128||v<=-1||v>=128)continue;
    uvz[k]=u;uvz[k+1]=v;uvz[k+2]=depth;nearest=Math.min(nearest,depth);inside++;
  }
  for(let i=0;i<m.count;i++){
    const k=3*i, u=uvz[k],v=uvz[k+1],z=uvz[k+2];
    if(!Number.isFinite(z))continue;
    const tag=m.color[k+2], packed=m.color[k]*256+m.color[k+1];
    const w=Math.exp(-(z-nearest)*128/(5*radius)-3*sep[tag>>5]/mean)*(.15+((tag&31)/31)**2);
    for(let y=Math.floor(v); y<=Math.floor(v)+1;y++)for(let x=Math.floor(u);x<=Math.floor(u)+1;x++){
      const d=(u-x)**2+(v-y)**2;
      if(d>=1||x<0||x>=128||y<0||y>=128)continue;
      const h=y*128+x, weight=w*Math.exp(-d/(2*.22**2));
      hits[h]++;e[h]+=Math.exp(-d/(2*.2**2));sum[4*h]+=weight;
      for(let ch=0;ch<3;ch++)sum[4*h+1+ch]+=weight*((packed>>(10-5*ch))&31);
    }
  }
  function total(table,i){
    let sum=0;
    for(let v=-1;v<=1;v++)for(let u=-1;u<=1;u++){
      const x=Math.abs((i%128)+u), y=Math.abs((i>>7)+v);
      sum+=table[(y===128?126:y)*128+(x===128?126:x)];
    }
    return sum;
  }
  for(let i=0;i<n;i++)mask[i]=e[i]>=Math.max(.13,Math.min(1.3,.09*total(hits,i)/(9*Math.PI)));
  let pixels=0;
  for(let i=0;i<n;i++)if(mask[i]||(e[i]>0 && total(mask,i)>=6)){
    for(let j=0;j<3;j++)rgb[i*3+j]=round(sum[i*4+1+j]/sum[i*4]*(255/31));
    pixels++;
  }
  return {rgb,inside,pixels,points:p};
}
