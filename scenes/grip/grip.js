// Align training contours with a posed figure. Every transform remains explicit.
function gripEngine(bank){
  const prior=humanEngine(bank);
  const links={wrist:[5,6],ankle:[11,12],hip:[7,8]};
  const other={'tennis racket':['tennis racquet','racket','racquet'],
    'baseball bat':['bat'],'motorcycle':['motorbike'],'bicycle':['bike','cyclist'],
    'skateboard':['skateboarding','skateboarder'],'snowboard':['snowboarding','snowboarder'],
    'skis':['skiing','ski','skier'],'cell phone':['phone'],'dining table':['table'],
    'surfboard':['surfer','surfing'],'sports ball':['ball'],'couch':['sofa']};
  const norm=t=>t.replace(/(ing|ed|s)$/,'');
  const freq={},pool={};
  function box(shapes){
    const q=shapes.flat(),x=q.map(p=>p[0]),y=q.map(p=>p[1]);
    const a=Math.min(...x),b=Math.max(...x),c=Math.min(...y),d=Math.max(...y);
    return {center:[(a+b)/2,(c+d)/2],wh:[b-a,d-c],span:Math.max(b-a,d-c)};
  }
  for(const pose of bank.poses){
    const outline=bank.outlines[pose.id];
    for(const t of pose.tags)freq[norm(t)]=(freq[norm(t)]||0)+1;
    if(!outline.body.length)continue;
    for(const [category,shapes] of Object.entries(outline.props)){
      const bounds=box(shapes);
      if(bounds.span>=8&&Math.min(...bounds.wh)>1)(pool[category]??=[]).push({pose,shapes,bounds});
    }
  }
  const names=Object.keys(pool).filter(n=>pool[n].length>1);
  const lex=names.flatMap(name=>[name,...other[name]||[]].map(w=>({
    name,w,re:new RegExp('\\b'+w+'(?:s|es)?\\b')
  }))).sort((a,b)=>b.w.length-a.w.length);
  function nearest(shapes,targets){
    let best={distance:Infinity};
    for(const [id,j] of targets)for(const path of shapes){
      let a=path.at(-1);
      for(const b of path){
        const dx=b[0]-a[0],dy=b[1]-a[1];
        const t=Math.min(1,Math.max(0,((j[0]-a[0])*dx+(j[1]-a[1])*dy)/(dx*dx+dy*dy||1)));
        const hit=[a[0]+dx*t,a[1]+dy*t],delta=j.map((v,i)=>v-hit[i]);
        const distance=Math.hypot(...delta);
        if(distance<best.distance)best={id,distance,hit,delta};
        a=b;
      }
    }
    return best;
  }
  function run(text,seed=123,mode='cut',opts={}){
    if(!['posed','boxes','snap','cut','native'].includes(mode))throw Error('Unknown mode');
    const p=prior.run(text,seed,'posed',opts);p.mode=mode;
    if(mode==='posed')return p;
    const words=text.toLowerCase().replace(/-/g,' ');
    const human=/\b(person|people|men|man|woman|women|boy|girl|child|children|players?|skier|surfer|skateboarder|snowboarder|cyclist|runner|batter|rider)\b/;
    if(!human.test(words)||/\b(?:no|without|empty of)\s+(?:a |any )?(?:person|people|players?)\b/.test(words))return p;
    const match=lex.map(t=>({...t,at:words.search(t.re)})).filter(t=>t.at>=0)
      .sort((a,b)=>a.at-b.at)[0];
    if(!match)return p;
    const name=match.name,rule=bank.rules[name],group=rule.group;
    const bag=new Set((words.match(/[a-z]+/g)||[]).map(norm));
    const rank=pool[name].map(r=>{
      const tags=r.pose.tags.map(norm).filter(t=>bag.has(t));
      return {...r,score:tags.reduce((s,t)=>s+Math.log((bank.poses.length+1)/(1+freq[t])),0)};
    }).sort((a,b)=>b.score-a.score);
    const top=rank.filter(r=>r.score>=rank[0].score*.82).slice(0,12);
    const key=Math.imul(seed,2654435761)>>>0;
    const src=top[key%top.length],j=src.pose.joints,target=src.pose.boxes[name];
    const ratio=b=>Math.log(b.wh[0]/b.wh[1]);
    // The outline donor is different from the training image supplying
    // the actor. Native is an explicit same-image diagnostic only.
    const options=pool[name].filter(t=>t.pose.id!==src.pose.id)
      .sort((a,b)=>Math.abs(ratio(a.bounds)-ratio(src.bounds))-Math.abs(ratio(b.bounds)-ratio(src.bounds)));
    const donor=mode==='native'?src:options[(key>>>9)%Math.min(4,options.length)];
    const s=mode==='native'?1:target[2]/donor.bounds.span;
    const center=mode==='native'?donor.bounds.center:target.slice(0,2);
    const shapes=donor.shapes.map(path=>path.map(q=>q.map((v,k)=>center[k]+s*(v-donor.bounds.center[k]))));
    const near=nearest(shapes,links[group].map(i=>[i,j[i]]));
    const strength=['cut','snap'].includes(mode)?Math.max(0,Math.min(1,opts.strength??1)):0;
    const shift=near.delta.map(v=>v*strength);
    const bodyShapes=bank.outlines[src.pose.id].body,cut=['cut','native'].includes(mode);
    const old=p.objects.find(o=>o.kind==='actor');
    const pc=old?.ink||'#4985bb';
    const person={kind:'actor',name:'person',term:'person',key:seed,id:src.pose.id,joints:j,
      ink:pc,ops:[],center:box(bodyShapes).center,scale:1,shapes:cut?bodyShapes:null};
    person.xy=[...person.center];
    const colors={red:'#cb5440',blue:'#447bb7',yellow:'#f6be3c',green:'#46956d',pink:'#ea87a3',black:'#394254',purple:'#9957ae',white:'#efeadd'};
    const word=words.slice(0,match.at).trim().split(' ').at(-1);
    const prop={kind:'silhouette',name,term:match.w,id:donor.pose.id,key,ops:[],shapes:donor.shapes,
      xy:center.map((v,k)=>v+shift[k]),center:donor.bounds.center,scale:s,ink:colors[word]||['#dc663e','#ebb844','#339b94','#8d72b4'][(key>>>11)%4]};
    // Keep all panels in the same camera when the only difference is contact.
    const all=[...bodyShapes.flat(),...shapes.flat(),...shapes.flat().map(q=>q.map((v,k)=>v+near.delta[k]))];
    const frame=box([all]),zoom=796/Math.max(222,frame.span);
    for(const o of [prop,person]){
      o.xy=o.xy.map((v,k)=>512+(v-frame.center[k])*zoom);o.scale*=zoom;
    }
    return {...p,objects:[prop,person],applied:false,relation:'interaction',selection:{
      name,person:src.pose.id,donor:donor.pose.id,sourceTags:src.pose.tags,box:target,
      candidates:top.map(r=>[r.pose.id,r.score]),rule,nearest:near,strength,shift,zoom}};
  }
  return {run,draw:prior.draw,names};
}
function cutLayer(c,o,p){
  const g=c.getContext('2d'),shapes=o.shapes;
  g.setTransform(2.2,0,0,2.2,320-2.2*o.center[0],320-2.2*o.center[1]);
  g.lineCap=g.lineJoin='round';
  function trace(){
    g.beginPath();
    for(const poly of shapes){
      g.moveTo(...poly[0]);
      for(let i=1;i<poly.length;i++)g.lineTo(...poly[i]);
      g.closePath();
    }
  }
  const edge='#152b3a';
  trace();g.fillStyle=p.outline?'#fffaef':o.ink;g.fill();
  if(o.kind==='actor'&&!p.outline){
    const skin=['#ce8b60','#f2b78c','#9d6042','#e8a378'][(o.key>>>7)%4],j=o.joints;
    const mid=(a,b)=>j[a].map((v,k)=>(v+j[b][k])/2);
    const a=mid(1,2),b=mid(7,8),u=Math.max(.58,Math.min(1.24,Math.hypot(a[0]-b[0],a[1]-b[1])/60));
    g.save();g.clip();
    function line(points,size,color){
      g.beginPath();g.moveTo(...points[0]);for(const pt of points.slice(1))g.lineTo(...pt);
      g.lineWidth=size*u;g.strokeStyle=color;g.stroke();
    }
    for(let l=0;l<2;l++){
      line([j[7+l],j[9+l],j[11+l]],30,'#394f69');
      line([j[11+l],[j[11+l][0],j[11+l][1]+7*u]],16,edge);
    }
    line([j[7],j[8]],24,'#394f69');
    line([j[0],j[0]],36,skin);
    const [x,y]=j[0];line([[x-14*u,y-9*u],[x,y-16*u],[x+13*u,y-10*u]],14,edge);
    for(let l=0;l<2;l++){
      line([j[3+l],j[5+l]],17,skin);
      line([j[1+l],mid(1+l,3+l)],23,o.ink);
      const eye=[x+(l?5:-5)*u,y];line([eye,eye],2.7,edge);
    }
    g.restore();
  }
  trace();g.lineWidth=(o.kind==='actor'?2.6:Math.min(3,2.8/(o.scale/3)))*p.width/5.8;
  g.strokeStyle=p.outline?o.ink:edge;g.stroke();g.resetTransform();
  if(p.shade)illuminate(g,p);
  return c;
}
