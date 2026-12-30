// The slider targets are differences measured in within-style standard deviations.
function measure(a){
 let m=1e-8,x=0,y=0,xx=0,yy=0,xy=0,xxy=0,gray=0,r=0,t=0,gg=0,gx=0,gy=0,edge=0,satc=0,xxx=0;
 for(let i=0;i<4096;i++){
   let R=a[i*3],G=a[i*3+1],B=a[i*3+2],u=i%64,v=i>>6;
   let g=(R+G+B)/3,w=clip((.97-g)/.23);
   m+=w;x+=u*w;y+=v*w;xx+=w*u*u;yy+=w*v*v;xy+=w*u*v;xxy+=w*u*u*v;
   gray+=w*g;gg+=w*g*g;gx+=u*w*g;gy+=v*w*g;r+=w*(R-B);t+=w*(G-.5*(R+B));
   if(v>0)edge+=Math.abs(g-(a[3*i-192]+a[3*i-191]+a[3*i-190])/3);
   satc+=w*(Math.max(R,G,B)-Math.min(R,G,B));xxx+=w*u*u*u;
 }
 x/=m;y/=m;gray/=m;
 let sx=Math.sqrt(Math.max(.01,xx/m-x*x)),sy=Math.sqrt(Math.max(.01,yy/m-y*y));
 return [x,y,sx,sy,(xy/m-x*y)/(sx*sy),(xxy/m-y*xx/m-2*x*xy/m+2*x*x*y)/(sx*sx*sy),
    gray,r/m,t/m,Math.sqrt(Math.max(0,gg/m-gray*gray)),(gx/m-x*gray)/sx,(gy/m-y*gray)/sy,
    m,edge/4096,satc/m,(xxx/m-3*x*xx/m+2*x*x*x)/(sx*sx*sx)]
}
const dot=(a,b)=>a.reduce((s,v,j)=>s+v*b[j],0),mul=(a,k)=>a.map(x=>x*k),add=(a,b)=>a.map((x,i)=>x+b[i]);
const cap=(a,r)=>mul(a,Math.min(1,r/Math.max(1e-10,Math.sqrt(dot(a,a)))));
const mixRows=(a,b)=>b[0].map((_,j)=>a.reduce((s,v,i)=>s+v*b[i][j],0));
function inverseMap(A,lambda){
 // Row reduction on [AAᵀ + λI | A] gives the damped right inverse transposed.
 const n=A.length,T=A.map((row,i)=>A.map((r,j)=>dot(row,r)+(i===j?lambda:0)).concat(row));
 for(let j=0;j<n;j++){
   let v=T[j][j];T[j]=mul(T[j],1/v);
   for(let i=0;i<n;i++)if(i!==j)T[i]=add(T[i],mul(T[j],-T[i][j]));
 }
 return T.map(row=>row.slice(n))
}
function experiment(c,k,seed,base){
 const map=db.maps[c+'_'+k],d=base.length,M=map.matrix,zero=base.map(()=>0);
 const original=sample(seed,k,base),ref=measure(original.out);
 let cached={};
 function get(h,show=false){
  const im=sample(seed,k,add(base,h),true,true,show);
  return {im,h,y:measure(im.out).map((q,i)=>(q-ref[i])/map.scale[i])}
 }
 function local(h,step,weight,lambda,n){
  const A=M.map(r=>mul(r,weight));
  while(A.length<n)A.push(Array(d).fill(0));
  for(let j=0;j<d;j++){
   let e=h.slice();e[j]+=step;const a=get(e).y;e[j]-=2*step;const b=get(e).y;
   for(let i=0;i<n;i++)A[i][j]+=(i<12?1-weight:1)*(a[i]-b[i])/(2*step)
  }
  return inverseMap(A,lambda)
 }
 function run(method,goal,res=-1,mag=0){
  let start=res<0?zero:mul(map.residual[res],mag);
  const n=method==='extended'?16:12;
  goal=goal.slice(0,n);
  if(method==='adaptive'||method==='refreshed'||method==='extended'){
   let best=get(start),h=start.slice(),bestCost=Infinity;
   const err=obj=>goal.map((v,i)=>v-obj.y[i]);
   let error=err(best);bestCost=dot(error,error);
   function update(B,steps,rate,radius){
     for(let i=0;i<steps;i++){
      h=cap(add(h,cap(mixRows(mul(error,rate),B),radius)),3);
      let v=get(h);error=err(v);const cost=dot(error,error);
      if(cost<bestCost){best=v;bestCost=cost}
     }
   }
   if(bestCost>1e-12){
    if(!cached[n])cached[n]=local(zero,.55,.1,.012,n);
    update(cached[n],8,.85,1.8);
    if(method!=='adaptive' && bestCost>.13**2){
      h=best.h.slice();error=err(best);update(local(h,.275,.05,.005,n),6,.8,1.4)
    }
   }
   return get(best.h,true)
  }
  let axes=map[method],amounts=goal.map((v,i)=>v/dot(M[i],axes[i]));
  return get(cap(add(start,mixRows(amounts,axes)),3),true)
 }
 return {original,ref,run,get,map}
}
