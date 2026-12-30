// Unpack a class only on first use. All arrays in the file are little-endian float32.
const F=n=>new Float32Array(n),clip=x=>Math.max(0,Math.min(1,x));
const ranges=[[0,28],[28,43],[43,45],[45,48],[48,72]];
const types=['Geometry','Pigment','Shading','Material response','Texture'];
const materialNames=['Patent','Suede / nubuck','Mesh','Textile','Leather','Synthetic / rubber','Other'];
const classNames=['Sneakers','Heels','Ankle boots','Sandals','Tall boots','Flats'];
const measures=['Horizontal position','Vertical position','Width','Height','Tilt','Profile bend','Brightness','Red vs blue','Green vs magenta','Contrast','Right light','Lower light','Area','Edge strength','Color range','Skew'];
const groups=[0,0,0,0,0,0,1,1,1,3,2,2,0,3,1,0];
function decode(str){
 const data=atob(str),u=new Uint8Array(data.length);
 for(let i=0;i<u.length;i++)u[i]=data.charCodeAt(i);
 return new Float32Array(u.buffer)
}
function weights(c){
 const m=db[c];
 if(typeof m.mean==='string')for(const k of Object.keys(m))m[k]=decode(m[k]);
 return m
}
function random(seed){
 let s=seed>>>0;
 function u(){s=(s+0x6D2B79F5)|0;let v=Math.imul(s^(s>>>15),1|s);v^=v+Math.imul(v^(v>>>7),61|v);return ((v^(v>>>14))>>>0)/4294967296}
 return {u,g:()=>Math.sqrt(-2*Math.log(1-u()))*Math.cos(Math.PI*2*u())}
}
function drawShoe(c,seed){
 let rng=random(seed),m=weights(c);
 const pick=probs=>{let u=rng.u(),j=0;while(j<probs.length-1 && u>probs[j])u-=probs[j++];return j};
 let k=pick(m.weight),tag=pick(m.material_prob.slice(k*7,k*7+7));
 let z=m.mean.slice(k*72,k*72+72),normal=Array.from({length:72},rng.g);
 for(let j=0;j<72;j++)for(let i=0;i<=j;i++)z[j]+=m.root[(k*72+j)*72+i]*normal[i];
 for(let j=0;j<3;j++)z[45+j]+=m.effect[3*tag+j];
 return {k,tag,c,z,noise:Float32Array.from({length:4096},rng.g)}
}
function interp(src,n,channels=1){
 const out=F(4096*channels);
 for(let y=0;y<64;y++)for(let x=0;x<64;x++){
  let xx=Math.min(n-1,Math.max(0,(x+.5)*n/64-.5)),yy=Math.min(n-1,Math.max(0,(y+.5)*n/64-.5));
  let i=xx|0,j=yy|0,u=xx-i,v=yy-j,a=(j*n+i)*channels,b=i===n-1?0:channels,d=j===n-1?0:n*channels;
  for(let t=0;t<channels;t++,a++)out[(y*64+x)*channels+t]=
   ((1-u)*src[a]+u*src[a+b])*(1-v)+((1-u)*src[a+d]+u*src[a+b+d])*v
 }
 return out
}
function pool(a,n){
 let r=F(n*n),w=64/n;
 for(let j=0;j<4096;j++)r[Math.floor(j/64/w)*n+Math.floor((j%64)/w)]+=a[j]/(w*w);
 return interp(r,n)
}
function noiseBands(noise){
 const a=pool(noise,32),b=pool(noise,16);
 return [noise.map((v,i)=>v-a[i]),a.map((v,i)=>v-b[i])]
}
function render(c,z,bands,background=1){
 const m=weights(c),out=F(12288),mask=F(4096);
 const field=(key,from,to,size,count=1)=>{
  const a=m[key+'0'].slice(),t=m[key+'1'];
  for(let i=from;i<to;i++){
    let base=(i-from)*a.length,x=z[i];
    for(let j=0;j<a.length;j++)a[j]+=x*t[base+j]
  }
  return interp(a,size,count)
 };
 const sd=field('shape',0,28,32),ch=field('chroma',31,43,16,2),pat=field('pattern',48,72,32);
 const [edge,contrast,gain]=m.params,amp=v=>Math.max(.002,Math.min(.35,Math.exp(v)));
 const a=contrast*amp(z[45]),b=gain*amp(z[46]),d=gain*amp(z[47])*2;
 for(let i=0;i<4096;i++){
   const alpha=mask[i]=clip(.5+edge*sd[i]),r=z[29]+ch[2*i],g=z[30]+ch[2*i+1];
   const base=z[28]+z[43]*((i%64+.5)/32-1)+z[44]*(((i>>6)+.5)/32-1)+a*pat[i]+b*bands[0][i]+d*bands[1][i];
   out[i*3]=background-alpha*(background-clip(base+r));out[i*3+1]=background-alpha*(background-clip(base+g));out[i*3+2]=background-alpha*(background-clip(base-r-g))
 }
 return {out,mask}
}
function swap(A,B,choice,tag=-1){
 const z=A.z.slice(),m=weights(A.c);
 for(let j=0;j<5;j++)if(choice[j])z.set(B.z.subarray(...ranges[j]),ranges[j][0]);
 const original=choice[3]?B.tag:A.tag;
 if(tag>=0)for(let j=0;j<3;j++)z[45+j]+=m.effect[tag*3+j]-m.effect[original*3+j];
 return render(A.c,z,noiseBands(choice[4]?B.noise:A.noise))
}
function basis(m,k){
 // Blockwise Cholesky factors of the stored within-style covariance.
 const B=Array.from({length:72},()=>new Float64Array(72));
 for(const [a,b] of ranges)for(let i=a;i<b;i++)for(let j=a;j<=i;j++){
    let v=0;
    for(let p=0;p<=j;p++)v+=m.root[(72*k+i)*72+p]*m.root[(72*k+j)*72+p];
    for(let p=a;p<j;p++)v-=B[i][p]*B[j][p];
    B[i][j]=i===j?Math.sqrt(Math.max(1e-16,v)):v/B[j][j];
 }
 return B
}
function solve(A,index,size,restrict,n){
 const m=weights(A.c),B=basis(m,A.k),s=scales[A.c][A.k],bands=noiseBands(A.noise);
 const original=render(A.c,A.z,bands),ref=measure(original.out),goal=Array(n).fill(0);goal[index]=size;
 const [lo,hi]=restrict?ranges[groups[index]]:[0,72];
 function test(h){
   let z=A.z.slice();
   for(let i=lo;i<hi;i++)for(let j=lo;j<=i;j++)z[i]+=B[i][j]*h[j-lo];
   const im=render(A.c,z,bands),delta=measure(im.out).map((v,i)=>(v-ref[i])/s[i]);
   const e=goal.map((v,i)=>v-delta[i]);
   return {im,h,e,cost:dot(e,e)}
 }
 let best=test(Array(hi-lo).fill(0));
 for(let pass=0;pass<2 && best.cost>(pass?.13**2:0);pass++){
    const step=pass?.275:.55, J=goal.map(()=>Array(hi-lo).fill(0));
    for(let j=0;j<hi-lo;j++){
      const h=best.h.slice();h[j]+=step;const plus=test(h);h[j]-=2*step;const minus=test(h);
      for(let i=0;i<n;i++)J[i][j]=(minus.e[i]-plus.e[i])/(2*step)
    }
    const inv=inverseMap(J,pass?.005:.012);
    let cur=best;
    for(let iter=0;iter<(pass?6:8);iter++){
       const step=cap(mixRows(mul(cur.e,pass?.8:.85),inv),pass?1.4:1.8);
       cur=test(cap(add(cur.h,step),3));
       if(cur.cost<best.cost)best=cur
    }
 }
 return best.im
}
