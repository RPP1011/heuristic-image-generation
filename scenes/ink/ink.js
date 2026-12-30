// Preserve stroke interiors. All coordinates, selections and transforms live in the exported plan.
function inkEngine(bank){
  const prior=gripEngine(bank),poses=new Map(bank.poses.map(p=>[p.id,p]));
  const aliases={'tennis racket':'tennis racquet',motorcycle:'motorbike','dining table':'table',
    tv:'television',tie:'necktie',bottle:'wine bottle',handbag:'purse',boat:'sailboat',
    'sports ball':'baseball','potted plant':'house plant',snowboard:'skateboard'};
  const labels={'sports ball':['ball'],'tennis racket':['racket','racquet'],'baseball bat':['bat'],
    bicycle:['bike'],motorcycle:['motorbike'],'cell phone':['phone'],'dining table':['table']};
  const lex=Object.keys(bank.rules).flatMap(name=>[name,...labels[name]||[]].map(word=>({
    name,word,rx:new RegExp('\\b'+word+'(?:s|es)?\\b','i')
  }))).sort((a,b)=>b.word.length-a.word.length);
  function bounds(points){
    const lo=[0,1].map(k=>Math.min(...points.map(p=>p[k]))),hi=[0,1].map(k=>Math.max(...points.map(p=>p[k])));
    return {center:lo.map((v,k)=>(v+hi[k])/2),span:Math.max(...lo.map((v,k)=>hi[k]-v))};
  }
  function principal(points){
    let xx=0,yy=0,xy=0;
    const [a,b]=[0,1].map(k=>points.reduce((s,p)=>s+p[k],0)/points.length);
    for(const [x,y] of points){xx+=(x-a)**2;yy+=(y-b)**2;xy+=(x-a)*(y-b)}
    return {angle:.5*Math.atan2(2*xy,xx-yy),anisotropy:Math.hypot(2*xy,xx-yy)/(xx+yy||1)};
  }
  function model(name,key){
    const category=aliases[name]||name,items=bank.atlas[category];
    if(!items)return null;
    const f=items[(key>>>6)%items.length];
    return {name,term:name,category,key,kind:'drawing',source:f.id,faces:f.faces,support:f.support,
      lines:f.lines.map(q=>q.map(([x,y])=>[x-128,y-128])),center:[0,0],ops:[]};
  }
  // Distance from an articulated landmark to the ink, in screen coordinates.
  function nearest(o,q){
    let best={distance:Infinity};
    for(const line of o.lines)for(let i=1;i<line.length;i++){
      const a=line[i-1],b=line[i],x=o.xy[0]+o.scale*a[0],y=o.xy[1]+o.scale*a[1],
        u=o.scale*(b[0]-a[0]),v=o.scale*(b[1]-a[1]);
      const t=Math.min(1,Math.max(0,((q[0]-x)*u+(q[1]-y)*v)/(u*u+v*v||1)));
      const delta=[q[0]-x-t*u,q[1]-y-t*v],distance=Math.hypot(...delta);
      if(distance<best.distance)best={distance,delta};
    }
    return best;
  }
  function run(text,seed=123,mode='scene',opts={}){
    if(!['snap','flat','detail','align','scene'].includes(mode))throw Error('Unknown ink mode');
    const p=prior.run(text,seed,'snap',opts);p.mode=mode;
    if(mode==='snap')return p;
    const s=p.selection,actor=p.objects.find(o=>o.kind==='actor');
    const screen=v=>v.map((x,k)=>actor.xy[k]+(x-actor.center[k])*actor.scale);
    if(!s?.rule){
      if(mode==='scene'){
        p.objects=p.objects.map(o=>{
          if(o.kind==='actor'||o.kind==='part'||!o.ops.length)return o;
          const q=model(o.name,o.key);
          if(!q)return o;
          p.context=true;
          return {...q,ink:o.ink,xy:o.xy,term:o.term,scale:Math.max(...extent(o))*o.scale/228};
        });
      }
      return p;
    }
    const old=p.objects[0],key=old.key;
    const shape=model(old.name,key);
    const pose=poses.get(s.person);
    if(shape){
      shape.ink=old.ink;shape.term=old.term;
      shape.xy=screen(s.box.slice(0,2));
      shape.scale=s.box[2]*actor.scale/228;
      const q=screen(actor.joints[s.nearest.id]);
      const align=['align','scene'].includes(mode);
      const from=principal(shape.lines.flat()),to=principal(bank.outlines[s.person].props[old.name].flat());
      // Only rotate strongly directional shapes. Resolve the 180 degree ambiguity
      // by preferring the end with less pen mass near the chosen hand.
      let theta=0;
      if(align&&from.anisotropy>.56&&to.anisotropy>.53){
        theta=to.angle-from.angle;
        if(s.rule.group==='wrist'){
          const projection=shape.lines.flat().map(([x,y])=>x*Math.cos(from.angle)+y*Math.sin(from.angle));
          const mid=(Math.max(...projection)+Math.min(...projection))/2;
          const mass=projection.reduce((a,b)=>a+b-mid,0);
          const hand=(q[0]-shape.xy[0])*Math.cos(to.angle)+(q[1]-shape.xy[1])*Math.sin(to.angle);
          if(hand*mass>0)theta+=Math.PI;
        }else theta-=Math.round(theta/Math.PI)*Math.PI;
      }
      const c=Math.cos(theta),d=Math.sin(theta);
      shape.lines=shape.lines.map(line=>line.map(([x,y])=>[x*c-y*d,x*d+y*c]));
      const bb=bounds(shape.lines.flat());
      shape.lines=shape.lines.map(line=>line.map(a=>a.map((v,k)=>v-bb.center[k])));
      // Keep the same unrotated scale so the contact test isolates orientation.
      shape.scale*=Math.min(1,265/bb.span);
      const hit=nearest(shape,q);
      shape.xy=shape.xy.map((v,k)=>v+s.strength*hit.delta[k]);
      s.register={joint:s.nearest.id,theta,from,to,hit,source:shape.source};
      p.objects[0]=shape;
    }
    if(mode==='scene'){
      const extras=[],used=new Set([old.name]);
      for(const t of lex){
        if(used.has(t.name)||!t.rx.test(text))continue;
        const object=model(t.name,(key+Math.imul(extras.length+1,2246822519))>>>0);
        if(!object)continue;
        const box=pose.boxes[t.name];
        if(box){
          object.xy=screen(box.slice(0,2));object.scale=box[2]*actor.scale/228;
        }else{
          const pos=extras.length;
          object.xy=[pos%2?837:187,Math.floor(pos/2)?232:800];object.scale=247/228;
        }
        object.ink=['#428e98','#dd7648','#c69739'][extras.length];
        const r=126*object.scale;
        object.xy=object.xy.map(x=>Math.max(Math.min(r,512),Math.min(Math.max(1024-r,512),x)));
        object.placement=box?'pose':'margin';
        extras.push(object);used.add(t.name);
        if(extras.length===3)break;
      }
      if(extras.length){p.context=true;p.objects.unshift(...extras)}
    }
    return p;
  }
  return {run,draw:prior.draw};
}

// Rasterize a shared footprint first. Interior lines change no exterior pixels.
function drawInk(c,o,p){
  const g=c.getContext('2d',{willReadFrequently:true}),w=c.width;
  g.translate(w/2,w/2);g.scale(2.2,2.2);
  g.lineJoin=g.lineCap='round';
  g.lineWidth=Math.max(4,p.width+3);g.strokeStyle='#152b3a';
  g.beginPath();
  for(const line of o.lines){
    g.moveTo(...line[0]);
    for(let i=1;i<line.length-1;i++){
      const [x,y]=line[i],b=line[i+1];
      g.quadraticCurveTo(x,y,(x+b[0])/2,(y+b[1])/2);
    }
    g.lineTo(...line.at(-1));
  }
  g.stroke();g.resetTransform();
  const data=g.getImageData(0,0,w,w),d=data.data;
  const mark=new Uint8Array(w*w),queue=new Int32Array(w*w);
  for(let i=0;i<mark.length;i++)mark[i]=d[4*i+3]>100?1:0;
  let size=1;
  mark[0]=2;
  function visit(i){if(!mark[i]){mark[i]=2;queue[size++]=i}}
  for(let k=0;k<size;k++){
    const i=queue[k],x=i%w;
    if(x>0)visit(i-1);if(x+1<w)visit(i+1);
    if(i>=w)visit(i-w);if(i+w<mark.length)visit(i+w);
  }
  const rgb=p.outline?[255,248,233]:o.ink.slice(1).match(/../g).map(s=>parseInt(s,16));
  const edge=[21,43,58],detail=p.mode!=='flat';
  for(let i=0;i<mark.length;i++){
    if(mark[i]===2){d[i*4+3]=0;continue}
    const rim=mark[i-5]===2||mark[i+5]===2||mark[i-5*w]===2||mark[i+5*w]===2;
    const tint=.08+.24*(1-i/mark.length);
    for(let k=0;k<3;k++)d[i*4+k]=rim||(detail&&mark[i])?edge[k]:rgb[k]*(1-tint)+[255,248,231][k]*tint;
    d[i*4+3]=255;
  }
  g.putImageData(data,0,0);
  if(p.shade)illuminate(g,p);
  return c;
}
