// Each example contains a binary shape, three generated surface fields,
// and two local deformation modes fitted to its nearest training silhouettes.
const clip=x=>Math.max(0,Math.min(1,x));
function getTexture(i,k){
 const e=db.examples[i],n=e.pixels.length;
 if(!e.decoded)e.decoded=Uint8Array.from(atob(e.paint),v=>v.charCodeAt(0));
 return Float64Array.from(e.decoded.subarray(k*n*3,(k+1)*n*3),v=>v/255)
}
function mean(a){
 const m=[0,0,0];
 for(let i=0;i<a.length;i++)m[i%3]+=a[i]*3/a.length;
 return m
}
function recolor(a,goal,weight){
 const avg=mean(a),d=goal.map((v,k)=>v-avg[k]),z=[...d,...d.map(Math.abs),Math.hypot(...d)];
 const gray=avg.reduce((s,v)=>s+v,0)/3;
 const coeff=Array.from({length:10},(_,i)=>[0,1,2].map(c=>z.reduce((s,v,j)=>s+db.color[i*7+j][c]*v,0)));
 const q=new Float64Array(a.length);
 for(let i=0;i<a.length;i+=3){
   const r=a[i],g=a[i+1],b=a[i+2],l=(r+g+b)/3,s=Math.max(r,g,b)-Math.min(r,g,b);
   const f=[r,g,b,l*l,l*l*l,s,l*s,(l-gray)**2,Math.max(l-.70,0),Math.max(.25-l,0)];
   for(let j=0;j<10;j++)for(let c=0;c<3;c++)q[i+c]+=f[j]*coeff[j][c]
 }
 const center=mean(q);
 return a.map((v,i)=>{
   const c=i%3,shift=v+d[c];
   return (1-weight)*clip(shift)+weight*clip(shift+q[i]-center[c])
 })
}
function warp(rgb,shape,a,b){
 if(!a&&!b)return rgb;
 const [mid,height,x1,y1,h1,x2,y2,h2]=shape;
 const xs=[],dy=[],sy=[];
 for(let i=0;i<64;i++){
   const proposed=i+a*x1[i]+b*x2[i];
   xs[i]=i===0?proposed:Math.max(xs[i-1]+.4,proposed);
   dy[i]=a*y1[i]+b*y2[i];
   sy[i]=Math.min(1.5,Math.max(.55,1+2*(a*h1[i]+b*h2[i])/height[i]))
 }
 const out=new Uint8ClampedArray(rgb.length).fill(255);
 let k=0;
 for(let x=0;x<64;x++){
   while(k<62&&xs[k+1]<x)k++;
   if(x<xs[0]||x>xs[63])continue;
   const t=clip((x-xs[k])/(xs[k+1]-xs[k])),mix=f=>f[k]+(f[k+1]-f[k])*t;
   for(let y=0;y<64;y++){
     const v=mix(mid)+(y-mix(mid)-mix(dy))/mix(sy),j=Math.floor(v);
     if(j<0||j>62)continue;
     const u=v-j;
     for(let c=0;c<3;c++){
       const p=3*(j*64+k)+c;
       out[(y*64+x)*3+c]=(1-u)*((1-t)*rgb[p]+t*rgb[p+3])+u*((1-t)*rgb[p+192]+t*rgb[p+195])
     }
   }
 }
 return out
}
function render(state){
 const {i,k,a,b,strength,color,weight,mode}=state;
 const e=db.examples[i];
 let tex=getTexture(i,k);
 if(strength>0){
   const target=color.match(/[0-9a-f]{2}/gi).map(v=>parseInt(v,16)/255);
   tex=recolor(tex,mean(tex).map((v,j)=>v+strength*(target[j]-v)),weight)
 }
 const rgb=new Uint8ClampedArray(64*64*3).fill(255);
 e.pixels.forEach((idx,j)=>{
    for(let c=0;c<3;c++)rgb[idx*3+c]=255-e.alpha[j]*(1-(mode==='mask'?.18:tex[j*3+c]))
 });
 return warp(rgb,e.shape,a,b)
}
