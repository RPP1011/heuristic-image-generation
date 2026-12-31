// Fit a relation in image coordinates after the subject layers have been rasterized.
// The original program is preserved so that the same appearance can be replayed.
function perchIntent(plan,mode,flip){
  const words=s=>String(s).toLowerCase().replace(/[^a-z0-9]+/g,' ').trim();
  const text=' '+words(plan.text)+' ';
  const p={mode,flip,active:false};
  if(mode==='off'||!plan.integration||plan.cluster||plan.background?.solo)return p;
  const rel=/ (on top of|atop|on|directly above|above|below|beneath|underneath|under|to the left of|to the right of|left of|right of) /g;
  const spans=plan.objects.map((o,i)=>{
    if(o.kind==='actor')return null;
    const terms=[o.term,o.name,o.category].filter(Boolean).map(words);
    const hits=terms.map(t=>({i,t,n:text.indexOf(' '+t+' ')})).filter(r=>r.n>=0);
    return hits[0];
  }).filter(Boolean);
  for(const m of text.matchAll(rel)){
    const first=spans.filter(s=>s.n+s.t.length<=m.index).sort((a,b)=>b.n-a.n)[0];
    const second=spans.filter(s=>s.n>=m.index+m[0].length-1).sort((a,b)=>a.n-b.n)[0];
    if(!first||!second||first.i===second.i)continue;
    let [a,b]=[first.i,second.i];
    const kind=m[1].includes('left')||m[1].includes('right')?'left':
        ['on','atop','on top of'].includes(m[1])?'on':'above';
    if((/below|under|beneath|right/.test(m[1]))!==flip)[a,b]=[b,a];
    if(plan.objects.length!==2)return {...p,reason:'requires two subjects'};
    return {...p,kind,a,b,phrase:m[1]};
  }
  return p;
}
function perchPrior(db,a,b){
  const pair=db[a+'|'+b],up=db['upper:'+a],down=db['lower:'+b];
  const entries=[[db['*'],6],[up,8],[down,8],[pair,40]].filter(([v])=>v);
  const w=entries.map(([v,k])=>k*v[0]/(v[0]+k));
  const mean=j=>entries.reduce((s,[v],i)=>s+w[i]*v[j],0)/w.reduce((a,b)=>a+b,0);
  return {logSize:mean(1),depth:mean(2),scatter:mean(3),counts:[up?.[0]||0,down?.[0]||0,pair?.[0]||0]};
}
function perchOutline(a){
  const low=Array(640).fill(-1),high=Array(640).fill(640),d=a.im.data;
  let l=640,r=-1,t=640,b=-1;
  for(let j=0;j<640*640;j++){
    if(d[4*j+3]<90)continue;
    const x=j%640,y=(j/640)|0;
    high[x]=Math.min(high[x],y);low[x]=y;
    l=Math.min(l,x);r=Math.max(r,x);t=Math.min(t,y);b=Math.max(b,y);
  }
  return {l,r,t,b,low,high,w:r-l+1,h:b-t+1};
}
function perchPlace(a,s,left,top){
  const u=s.u;
  a.u=u;
  a.o={...a.o,xy:[left+(320-s.l)*u,top+(320-s.t)*u],scale:u*2.2};
  a.box=[left,top,left+s.w*u,top+s.h*u];
  a.points=[];
  for(let x=s.l;x<=s.r;x+=3)if(s.low[x]>=s.b-.055*s.h)
    a.points.push([left+(x-s.l)*u,top+(s.low[x]-s.t)*u]);
}
function perchSeat(A,B,prior,rect){
  const w=A.w*A.u,W=B.w*B.u,h=A.h*A.u,H=B.h*B.u;
  if(rect)return {x:(W-w)/2,y:-h,contacts:[],samples:0};
  // For each candidate translation, calculate the vertical clearances along
  // facing contours. Place near first contact and prefer a wide support base.
  const span=Math.min(.30,Math.max(.12,prior.scatter*1.4))*W;
  const depth=Math.max(.022,Math.min(.115,prior.depth*.42))*Math.min(H,h);
  let best=null;
  for(let step=-16;step<=16;step++){
    const x=(W-w)/2+span*step/16,lines=[];
    for(let i=A.l;i<=A.r;i++){
      if(A.low[i]<0)continue;
      const sx=x+(i-A.l+.5)*A.u;
      const j=B.l+Math.floor(sx/B.u);
      if(j<B.l||j>B.r||B.high[j]===640)continue;
      const y=(B.high[j]-B.t)*B.u;
      lines.push({sx,y,delta:y-(A.low[i]+1-A.t)*A.u});
    }
    if(!lines.length)continue;
    const ds=lines.map(r=>r.delta).sort((a,b)=>a-b);
    const y=Math.min(ds[Math.floor(.035*ds.length)],ds[0]+depth)+depth;
    const hits=lines.filter(q=>q.delta<=y+2);
    const coverage=hits.length*A.u/Math.min(w,W);
    const base=hits.filter(q=>Math.abs(q.sx-x-w/2)<.31*w).length*A.u/w;
    const cost=2.2*coverage+base-.16*Math.abs(step/16)
      -Math.abs(y+h-depth)/Math.min(h,H)-Math.max(0,y+h-.4*H)/H;
    if(!best||cost>best.cost)best={cost,x,y,samples:lines.length,
      contacts:hits.filter((_,i)=>i%5===0).map(q=>[q.sx,q.y])};
  }
  return best||{x:(W-w)/2,y:-h,contacts:[],samples:0};
}
function perchFit(p,all,db){
  const r=p.perch;
  if(!r?.kind||all.length!==2)return false;
  const a=all[r.a],b=all[r.b],A=perchOutline(a),B=perchOutline(b);
  const prior=perchPrior(db,a.o.category,b.o.category);
  const ratio=r.kind==='on'?Math.max(.55,Math.min(1.22,Math.exp(prior.logSize))):
      Math.min(1.26,Math.max(.79,Math.max(A.w,A.h)*a.u/(Math.max(B.w,B.h)*b.u)));
  A.u=ratio*500/Math.max(A.w,A.h);B.u=500/Math.max(B.w,B.h);
  const w=A.w*A.u,h=A.h*A.u,W=B.w*B.u,H=B.h*B.u;
  const q=r.kind==='on'?perchSeat(A,B,prior,r.mode==='box'):
      r.kind==='above'?{x:(W-w)/2,y:-h-74,contacts:[]}:{x:-w-64,y:H-h,contacts:[]};
  const l=Math.min(q.x,0),t=Math.min(q.y,0),right=Math.max(q.x+w,W),bottom=Math.max(q.y+h,H);
  const scale=Math.min(1.28,860/(right-l),810/(bottom-t));
  const x=512-scale*(l+right)/2,y=548-scale*(t+bottom)/2;
  A.u*=scale;B.u*=scale;
  perchPlace(a,A,x+q.x*scale,y+q.y*scale);
  perchPlace(b,B,x,y);
  Object.assign(r,{active:true,prior,ratio,upperOrLeft:a.o.name,other:b.o.name,
      fitted:all.map(o=>({box:o.box,xy:o.o.xy,scale:o.o.scale})),
      samples:q.samples||0,contact:q.contacts.map(([i,j])=>[x+i*scale,y+j*scale])});
  return true;
}
function perchShadow(g,a,amount,points,surface){
  if(!points.length)return;
  const shade=surface(1024),c=shade.getContext('2d');
  c.filter='blur(6px)';c.fillStyle='#1c1822';c.beginPath();
  for(const [x,y] of points){c.moveTo(x+15,y);c.ellipse(x,y+6,15,10,0,0,Math.PI*2)}
  c.fill();c.filter='none';c.globalCompositeOperation='destination-in';
  c.drawImage(a.layer,a.o.xy[0]-320*a.u,a.o.xy[1]-320*a.u,640*a.u,640*a.u);
  g.save();g.globalAlpha=Math.min(.8,amount*.46);g.drawImage(shade,0,0);g.restore();
}
