// Fit a complete foreground to the background without changing relative transforms.
function anchorEngine(bank){
  const old=gatherEngine(bank);
  function run(text,seed=123,mode='anchor',opts={}){
    if(!['gather','site','shadow','light','anchor'].includes(mode))throw Error('Unknown integration mode');
    const p=old.run(text,seed,'gather',opts);
    if(mode==='gather')return p;
    p.mode=mode;
    p.integration={move:opts.move??1,cast:['shadow','anchor'].includes(mode)?opts.cast??1:0,
      bounce:['light','anchor'].includes(mode)?opts.bounce??1:0,overlay:!!opts.surfaces};
    return p;
  }
  return {run,draw:old.draw};
}
function surfaceField(bg,db){
  const maps=bg.sources.map(s=>atob(db.maps[s.image]));
  const field=new Uint8Array(3600);
  for(let y=0;y<60;y++)for(let i=0;i<60;i++){
    const x=bg.flip?59-i:i,source=bg.tiles[5*Math.floor(y/12)+Math.floor(x/12)];
    field[60*y+i]=maps[source].charCodeAt(60*y+x);
  }
  return field;
}
function siteTerms(field,model,x,y,w){
  const row=60*Math.max(0,Math.min(59,Math.floor(60*y)+1));
  const samples=[-2,-1,0,1,2].map(k=>field[row+Math.max(0,Math.min(59,Math.floor((x+k*w/8)*60)))]);
  const probability=samples.reduce((sum,id)=>sum+(model.p[id]??.012),0)/5;
  const surface=Math.log(.012+probability);
  const height=-.5*((y-model.y)/model.sd)**2;
  return {samples,surface,height,score:surface+height};
}
function anchorBounds(layer,o,model){
  const ctx=layer.getContext('2d'),im=ctx.getImageData(0,0,640,640),d=im.data;
  let l=640,r=0,t=640,b=0,n=0,total=0;
  const last=new Int16Array(640);last.fill(-1);
  for(let y=0;y<640;y++)for(let x=0;x<640;x++){
    const j=4*(640*y+x);if(d[j+3]<90)continue;
    n++;total+=.299*d[j]+.587*d[j+1]+.114*d[j+2];
    last[x]=y;l=Math.min(l,x);r=Math.max(r,x);t=Math.min(t,y);b=y;
  }
  if(!n)return null;
  const alias={motorbike:'motorcycle',television:'tv','tennis racquet':'tennis racket',table:'dining table',
    'teddy-bear':'teddy bear','house plant':'potted plant',sailboat:'boat',necktie:'tie','wine bottle':'bottle'};
  const name=[o.name,o.category,alias[o.name],alias[o.category]].find(k=>Object.hasOwn(model,k))||'*';
  const u=o.scale/2.2;
  const x=i=>o.xy[0]+(i-320)*u,y=i=>o.xy[1]+(i-320)*u;
  const points=[];
  for(let i=l;i<=r;i+=3)if(last[i]>=b-Math.max(4,.055*(b-t)))points.push([x(i),y(last[i])]);
  return {layer,im,o,u,box:[x(l),y(t),x(r),y(b)],name,points,lum:total/n};
}
function fitSite(field,all,db){
  if(!all.length)return {dx:0,dy:0,before:0,after:0};
  // Weight larger, lower layers more. Translate the entire scene rigidly.
  function score(dx,dy){
    let weighted=0,mass=0;
    for(const a of all){
      const [l,t,r,b]=a.box;
      if(l+dx<Math.min(l,14)||t+dy<Math.min(t,14)||r+dx>Math.max(r,1010)||b+dy>Math.max(b,1010))return -Infinity;
      const w=Math.sqrt((r-l+1)*(b-t+1))*(.3+Math.max(0,b)/1024);
      const terms=siteTerms(field,db.model[a.name],((l+r)*.5+dx)/1024,(b+dy)/1024,(r-l)/1024);
      weighted+=w*terms.score;mass+=w;
    }
    return weighted/mass-.44*((dx/150)**2+(dy/205)**2);
  }
  const result={dx:0,dy:0,before:score(0,0)};result.after=result.before;
  for(let y=-192;y<=192;y+=24)for(let x=-144;x<=144;x+=24){
    const value=score(x,y);
    if(value>result.after){result.dx=x;result.dy=y;result.after=value}
  }
  return result;
}
function lightProbe(g,a,dx,dy){
  const [l,t,r,b]=a.box;
  const left=Math.max(0,Math.min(1023,Math.floor(l+dx-40))),top=Math.max(0,Math.min(1023,Math.floor(t+dy-40)));
  const w=Math.max(1,Math.min(1024-left,Math.ceil(r+dx+40-left))),h=Math.max(1,Math.min(1024-top,Math.ceil(b+dy+40-top)));
  const data=g.getImageData(left,top,w,h).data;
  let count=0,leftY=0,rightY=0,ln=0,rn=0;
  const rgb=[0,0,0];
  for(let y=0;y<h;y+=9)for(let x=0;x<w;x+=9){
    const i=4*(y*w+x);
    const lum=.299*data[i]+.587*data[i+1]+.114*data[i+2];
    for(let k=0;k<3;k++)rgb[k]+=data[i+k];
    count++;
    if(x<w/2){leftY+=lum;ln++}else{rightY+=lum;rn++}
  }
  const avg=rgb.map(v=>v/count),level=(leftY+rightY)/count;
  const slope=Math.tanh((rightY/Math.max(1,rn)-leftY/Math.max(1,ln))/65);
  const gain=Math.max(.73,Math.min(1.36,(level+45)/(a.lum+45)))**.58;
  const tint=avg.map(v=>Math.min(1.12,Math.max(.88,1+.35*(v-level)/(level+35))));
  return {avg,slope,gain,tint};
}
function castLight(a,probe,amount){
  const rgba=a.im.data;
  for(let j=0;j<rgba.length;j+=4)if(rgba[j+3]){
    const x=(j/4)%640,y=Math.floor(j/2560);
    const light=probe.gain*(1+.26*probe.slope*(x-320)/320-.125*(y-320)/320);
    for(let k=0;k<3;k++){
      const reflected=.055*probe.avg[k];
      const v=rgba[j+k];
      rgba[j+k]=v+amount*(.945*v*light*probe.tint[k]+reflected-v);
    }
  }
  a.layer.getContext('2d').putImageData(a.im,0,0);
}
function contactShadow(g,a,probe,amount,surface){
  const [l,t,r,b]=a.box,w=r-l,h=b-t;
  if(h<12||w<10)return;
  const mask=surface(640),ctx=mask.getContext('2d');
  ctx.drawImage(a.layer,0,0);ctx.globalCompositeOperation='source-in';ctx.fillStyle='#211e25';ctx.fillRect(0,0,640,640);
  const skew=.50*probe.slope;
  g.save();g.translate(0,b);
  // Flatten the alpha silhouette away from the brighter half of the backdrop.
  g.transform(1,0,skew,-.18,0,0);
  g.globalAlpha=Math.min(.74,.29*amount);g.filter='blur(7px)';
  g.drawImage(mask,a.o.xy[0]-320*a.u,a.o.xy[1]-b-320*a.u,640*a.u,640*a.u);
  g.restore();
  g.save();g.globalAlpha=Math.min(.8,.46*amount);g.filter='blur(5px)';g.fillStyle='#211b23';g.beginPath();
  for(const [x,y] of a.points){
    const rx=Math.max(5,w*.038),ry=Math.max(3,Math.min(12,h*.023));
    g.moveTo(x+rx,y);g.ellipse(x,y,rx,ry,0,0,2*Math.PI);
  }
  g.fill();g.restore();
}
function integrate(g,p,surface,raster,bank){
  const cfg=p.integration,db=bank.surfaces;
  const field=surfaceField(p.background,db);
  const all=p.objects.map(o=>anchorBounds(raster(o,p),o,db.model)).filter(Boolean);
  const result=fitSite(field,all,db);
  const dx=cfg.move*result.dx,dy=cfg.move*result.dy;
  const probes=all.map(a=>lightProbe(g,a,dx,dy));
  const bottom=Math.max(...all.map(a=>a.box[3]));
  cfg.fit={...result,translation:[dx,dy]};
  cfg.layers=all.map((a,i)=>{
    const [l,t,r,b]=a.box;
    const terms=siteTerms(field,db.model[a.name],((l+r)/2+dx)/1024,(b+dy)/1024,(r-l)/1024);
    const free=/\b(flying|floating|hovering|airborne|in midair|in the air)\b/i.test(p.text);
    const eligible=!free&&(p.cluster||bottom-b<.13*(b-t)+10);
    return {name:a.o.name,model:a.name,box:a.box,probe:probes[i],samples:terms.samples,contacts:a.points.length,eligible:!!eligible};
  });
  g.save();g.translate(dx,dy);
  if(cfg.cast)all.forEach((a,i)=>{if(cfg.layers[i].eligible)contactShadow(g,a,probes[i],cfg.cast,surface)});
  all.forEach((a,i)=>{
    if(cfg.bounce)castLight(a,probes[i],cfg.bounce);
    g.save();g.translate(...a.o.xy);
    if(!cfg.cast){g.shadowColor='#7c513236';g.shadowOffsetX=3;g.shadowOffsetY=8;g.shadowBlur=13}
    const w=640*a.o.scale/2.2;
    g.drawImage(a.layer,-w/2,-w/2,w,w);g.restore();
  });
  g.restore();
  if(cfg.overlay){
    g.save();g.globalAlpha=.47;
    for(let r=0;r<60;r++)for(let c=0;c<60;c++){
      const k=field[60*r+c];g.fillStyle=k?'hsl('+((k*151)%360)+',65%,52%)':'#666';
      g.fillRect(c*1024/60,r*1024/60,18,18);
    }
    g.globalAlpha=1;g.strokeStyle='#fff';g.lineWidth=3;g.fillStyle='#ffc639';
    for(const a of all){
      const [l,t,r,b]=a.box;g.strokeRect(l+dx,t+dy,r-l,b-t);
      for(const [x,y] of a.points)g.fillRect(x+dx-4,y+dy-4,8,8);
    }
    g.restore();
  }
}
