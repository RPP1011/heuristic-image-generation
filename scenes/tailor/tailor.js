// A global similarity followed by a field of local similarity maps.
// COCO order after dropping eyes and ears. All fitting uses torso units.
const links=[[1,2],[1,7],[2,8],[7,8],[1,3],[2,4],[3,5],[4,6],[7,9],[8,10],[9,11],[10,12]];
const mean2=(a,b)=>[(a[0]+b[0])/2,(a[1]+b[1])/2];
const d2=([x,y],[a,b])=>(x-a)**2+(y-b)**2;
const boundValue=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));
const fitBuffer=new Map();
function controls(points){
  const neck=mean2(points[1],points[2]);
  return [...points,neck,mean2(points[0],neck),...links.map(([i,j])=>mean2(points[i],points[j]))];
}
function localMap(A,B,x,y,unit){
  let w=0,u=0,v=0,s=0,t=0,h=0,a=0,b=0;
  const X=x/unit,Y=y/unit;
  for(let i=0;i<A.length;i++){
    const px=A[i][0]/unit,py=A[i][1]/unit,qx=B[i][0]/unit,qy=B[i][1]/unit;
    const f=(i>=15 ? .45:1)/(.032+(X-px)**2+(Y-py)**2)**1.7;
    u+=f*px;v+=f*py;s+=f*qx;t+=f*qy;w+=f;
    h+=f*(px*px+py*py);a+=f*(px*qx+py*qy);b+=f*(px*qy-py*qx);
  }
  u/=w;v/=w;s/=w;t/=w;
  // Ridge towards an identity local rotation and scale.
  const ridge=.014*w;
  h+=ridge-w*(u*u+v*v);
  a=(a+ridge-w*(u*s+v*t))/h;b=(b-w*(u*t-v*s))/h;
  const mag=Math.hypot(a,b);
  if(mag<.1){a=1;b=0}else{
    const clip=boundValue(mag,.76,1.24)/mag;a*=clip;b*=clip;
  }
  return [unit*(s+a*(X-u)-b*(Y-v)),unit*(t+b*(X-u)+a*(Y-v))];
}
function matchFigure(o,p,rows,used){
  const J=o.joints,hip=mean2(J[7],J[8]),neck=mean2(J[1],J[2]);
  const unit=boundValue(Math.sqrt(d2(hip,neck)),27,87);
  const Z=J.map(([x,y])=>[(x-hip[0])/unit,(y-hip[1])/unit]);
  const bag=p.text.toLowerCase();
  const preferred=Object.entries({
    seat:/\b(sit|sitting|sits|seated|bench|chair|sofa|couch)\b/,
    ride:/\b(ride|riding|bicycle|bike|motorcycle|horse)\b/,
    board:/\b(snowboard|skateboard|ski|skiing|skier|skateboarder|skateboarding|snowboarding|skis)\b/,
    sport:/\b(tennis|baseball|frisbee|racket|bat|soccer)\b/,
    carry:/\b(holding|carrying|umbrella|book|laptop|phone)\b/,
    stand:/\b(standing|walking|waiting)\b/
  }).find(([,rx])=>rx.test(bag))?.[0];
  const candidates=[];
  for(const row of rows){
    if(row.ref.image_id===o.id)continue;
    let best;
    for(const flip of [1,-1])for(const swap of [0,1]){
      const S=row.joints.map((_,k)=>{
        const [x,y]=row.joints[!swap||k===0?k:k%2?k+1:k-1];return [flip*x,y];
      });
      let x=0,y=0,u=0,v=0;
      for(let i=0;i<13;i++){x+=S[i][0];y+=S[i][1];u+=Z[i][0];v+=Z[i][1]}
      x/=13;y/=13;u/=13;v/=13;
      let a=0,b=0,h=0;
      for(let i=0;i<13;i++){
        const X=S[i][0]-x,Y=S[i][1]-y,U=Z[i][0]-u,V=Z[i][1]-v;
        a+=X*U+Y*V;b+=X*V-Y*U;h+=X*X+Y*Y;
      }
      const angle=boundValue(Math.atan2(b,a),-.64,.64),scale=boundValue(Math.hypot(a,b)/h,.72,1.32);
      a=Math.cos(angle)*scale;b=Math.sin(angle)*scale;
      const tx=u-a*x+b*y,ty=v-b*x-a*y;
      const fit=S.map(([X,Y])=>[a*X-b*Y+tx,a*Y+b*X+ty]);
      const mse=fit.reduce((s,q,i)=>s+d2(q,Z[i]),0)/13;
      const cost=mse+.08*angle**2+.08*(scale-1)**2;
      if(!best||cost<best.cost)best={cost,flip,swap,a,b,tx,ty,mse,fit};
    }
    let r=Math.imul((o.key^row.ref.image_id^Math.imul(used.size,7711)),0x85ebca6b);
    r=Math.imul(r^(r>>>16),0xc2b2ae35);
    const g=-Math.log(-Math.log(((r>>>0)+.5)/4294967296));
    best.value=best.cost-(row.group===preferred ? .048:0)+.38*Number(used.has(row.id))-.022*g;
    candidates.push({...best,row});
  }
  candidates.sort((a,b)=>a.value-b.value);
  const chosen=candidates[0],{row,flip,swap,a,b,tx,ty}=chosen;
  const global=(x,y)=>[hip[0]+unit*(a*x*flip-b*y+tx),hip[1]+unit*(b*x*flip+a*y+ty)];
  const A=controls(chosen.fit.map(([x,y])=>[hip[0]+unit*x,hip[1]+unit*y])),B=controls(J);
  const amount=p.tailor.mode==='whole'?0:p.tailor.bend;
  function move([x,y]){
    if(!amount)return [x,y];
    const q=localMap(A,B,x,y,unit);
    const f=amount*Math.min(1,.85*unit/Math.max(.001,Math.hypot(x-q[0],y-q[1])));
    return [x+f*(q[0]-x),y+f*(q[1]-y)];
  }
  const aligned=A.slice(0,13).map(move);
  const rec={id:row.id,credit:row.ref,group:row.group,preferred,pose:o.id,unit,
    flip,swap,similarity:[a,b,tx,ty],bend:amount,aligned,
    before:Math.sqrt(chosen.mse),after:Math.sqrt(aligned.reduce((s,q,i)=>s+d2(q,J[i]),0)/13)/unit,
    candidates:candidates.slice(0,5).map(v=>[v.row.id,v.cost,v.value])};
  return {row,rec,global,move};
}

function sampleTile(row){
  if(fitBuffer.has(row.id))return fitBuffer.get(row.id);
  const tile=document.createElement('canvas'),c=tile.getContext('2d');
  tile.width=row.img.width;tile.height=row.img.height;c.drawImage(row.img,0,0);
  const im=c.getImageData(0,0,tile.width,tile.height);
  fitBuffer.set(row.id,im);return im;
}
function remap(c,o,fitted,p){
  const {row,rec,global,move}=fitted,src=sampleTile(row),ctx=c.getContext('2d');
  const W=src.width,H=src.height,buf=src.data,img=ctx.createImageData(640,640),dst=img.data;
  const [l,t,w,h]=row.box;
  const project=([x,y])=>[320+2.2*(x-o.center[0]),320+2.2*(y-o.center[1])];
  function vertex(i,j){
    const xy=global(l+w*i/W,t+h*j/H);
    return [...project(move(xy)),i-.5,j-.5];
  }
  let folded=0,total=0,cropped=0;
  function triangle(A,B,C){
    const dx=B[0]-A[0],dy=B[1]-A[1],ex=C[0]-A[0],ey=C[1]-A[1];
    const det=dx*ey-ex*dy;
    total++;
    if(det*rec.flip<=.001){folded++;return}
    const left=Math.min(A[0],B[0],C[0]),top=Math.min(A[1],B[1],C[1]);
    const right=Math.max(A[0],B[0],C[0]),bottom=Math.max(A[1],B[1],C[1]);
    if(left<0||top<0||right>640||bottom>640)cropped++;
    for(let y=Math.max(0,Math.floor(top));y<Math.min(640,bottom);y++){
      for(let x=Math.max(0,Math.floor(left));x<Math.min(640,right);x++){
        const u=x+.5-A[0],v=y+.5-A[1];
        const r=(u*ey-v*ex)/det,s=(v*dx-u*dy)/det;
        if(r<-.00001||s<-.00001||r+s>1.00001)continue;
        const a=boundValue(A[2]+r*(B[2]-A[2])+s*(C[2]-A[2]),0,W-1.00001);
        const b=boundValue(A[3]+r*(B[3]-A[3])+s*(C[3]-A[3]),0,H-1.00001);
        const m=a|0,n=b|0,i=4*(n*W+m),j=i+4*W;
        const fx=a-m,fy=b-n;
        const q0=(1-fx)*(1-fy)*buf[i+3],q1=fx*(1-fy)*buf[i+7],q2=(1-fx)*fy*buf[j+3],q3=fx*fy*buf[j+7];
        const alpha=q0+q1+q2+q3,d=4*(y*640+x);
        if(alpha<1||alpha<dst[d+3])continue;
        dst[d+3]=alpha;
        for(let k=0;k<3;k++)dst[d+k]=(q0*buf[i+k]+q1*buf[i+k+4]+q2*buf[j+k]+q3*buf[j+k+4])/alpha;
      }
    }
  }
  const nx=Math.ceil(W/4),ny=Math.ceil(H/4);
  let prev;
  for(let j=0;j<=ny;j++){
    const next=Array.from({length:nx+1},(_,i)=>vertex(i*W/nx,j*H/ny));
    if(j)for(let i=0;i<nx;i++){
      triangle(prev[i],prev[i+1],next[i]);triangle(next[i+1],next[i],prev[i+1]);
    }
    prev=next;
  }
  Object.assign(rec,{folded,total,cropped});
  ctx.putImageData(img,0,0);
  return c;
}
function tailorApply(all,p,bank,db,surface){
  const used=new Set();
  for(const [i,layer] of all.entries()){
    const o=layer.o;
    if(o.kind!=='actor')continue;
    const {rec,...fit}=matchFigure(o,p,bank.wardrobe,used);
    used.add(rec.id);
    rec.layer=i;rec.target=o.joints;rec.xy=o.xy;rec.scale=o.scale;rec.center=o.center;
    if(p.tailor.mode!=='perch'){
      const out=remap(surface(640),o,{...fit,rec},p);
      const updated=anchorBounds(out,o,db.model);
      if(updated)Object.assign(layer,updated);
      else rec.empty=true;
    }
    rec.box=layer.box;
    p.tailor.people.push(rec);
  }
}
function tailorShow(p){
  const people=p.tailor.people;
  $('bendBody').disabled=p.tailor.mode!=='tailor';
  const panel=$('fitting');panel.replaceChildren();
  for(const rec of people){
    const box=document.createElement('div'),preview=document.createElement('canvas');
    preview.width=560;preview.height=340;preview.style.width='100%';
    const g=preview.getContext('2d'),row=bank.wardrobe.find(r=>r.id===rec.id);
    g.fillStyle='#142e36';g.fillRect(0,0,560,340);
    const k=Math.min(220/row.img.width,290/row.img.height);
    g.drawImage(row.img,125-row.img.width*k/2,170-row.img.height*k/2,k*row.img.width,k*row.img.height);
    function bones(joints,col){
      g.strokeStyle=col;g.lineWidth=4;g.lineCap='round';g.beginPath();
      const point=([x,y])=>[401+(x-rec.center[0])*1.08,170+(y-rec.center[1])*1.08];
      for(const [a,b] of links){g.moveTo(...point(joints[a]));g.lineTo(...point(joints[b]))}
      g.moveTo(...point(joints[0]));g.lineTo(...point(mean2(joints[1],joints[2])));g.stroke();
    }
    bones(rec.target,'#ffc277');bones(rec.aligned,'#4cded1');
    const text=document.createElement('small');
    text.textContent=rec.credit.author+' · '+rec.group+' · '+rec.before.toFixed(2)+' → '+rec.after.toFixed(2)+' torso lengths RMS';
    box.append(preview,text);panel.append(box);
  }
  if(!people.length)panel.textContent='No fitted person in this plan.';
}
