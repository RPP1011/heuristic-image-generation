// Plan a single person and an object in a common torso frame.
// Geometry comes from COCO training annotations. Rendering uses independent sources.
function tandemIntent(text,model){
  const t=text.toLowerCase();
  if(!/\b(person|man|woman|lady|gentleman|cyclist|rider|skater|skateboarder|player|adult|guy)\b/.test(t)||
     /\b(no|without|nobody|empty|two|three|four|group|not|never|pair)\b/.test(t))return null;
  const aliases={'bicycle':'bike','baseball bat':'bat','cell phone':'phone','couch':'sofa'};
  const keys=Object.keys(model.pairs).filter(n=>new RegExp('\\b(?:'+n+(aliases[n]?'|'+aliases[n]:'')+')s?\\b').test(t));
  const names=keys.filter(n=>!keys.some(k=>k!==n&&k.includes(n)));
  if(names.length!==1)return null;
  const name=names[0],db=model.pairs[name];
  const tags=Object.keys(model.patterns).filter(k=>new RegExp('\\b(?:'+model.patterns[k]+')\\b').test(t));
  let role=['ride','board','seat','hand'].find(k=>tags.includes(k));
  if(!role&&tags.some(k=>['side','stand','walk'].includes(k)))role='side';
  if(!role||db.n<5)return null;
  if(role==='ride'&&name==='skateboard')role='board';
  return {name,role,tags};
}
function tandemPlan(p,bank,seed,mode,strength,text){
  const model=bank.tandem,query=tandemIntent(text,model);
  p.tandem={mode,active:false,query};
  if(!query||mode==='tailor'||!p.integration||p.background.solo)return;
  const {name,role}=query,db=model.pairs[name];
  let state=(seed^0xc15ad36b)>>>0;
  const draw=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return (state+.5)/4294967296};
  const gumbel=()=>-Math.log(-Math.log(draw()));
  const goal=role==='side'?['ride','board','seat','hand'].sort((a,b)=>(db.support[b]||0)-(db.support[a]||0))[0]:role;
  const site={ride:1,seat:1,board:2,hand:0}[goal]??db.nearest;
  const candidates=db.rows.map(r=>{
    const cost=.7*r.edge+Math.min(2,r.distance[site])*.85-.67*Number(r.terms.includes(goal));
    return {r,cost,rank:cost-.18*gumbel()};
  }).sort((a,b)=>a.rank-b.rank);
  const r=candidates[0].r;
  const standing=model.stand[Math.floor(draw()*model.stand.length)];
  const posture=role==='side'?standing:r;
  const sign=draw()<.5?-1:1;
  const joints=posture.j.map(([x,y])=>[x*sign,y]);
  const X=joints.map(q=>q[0]),Y=joints.map(q=>q[1]);
  const left=Math.min(...X)-.28,right=Math.max(...X)+.28,top=Math.min(...Y)-.4,bottom=Math.max(...Y)+.2;
  const mid=[(left+right)/2,(top+bottom+.2)/2];
  const [bx,by,bw,bh]=r.box;
  const options=[];
  for(const [v,view] of bank.ranks[name].entries())for(const [k,q] of view.entries()){
    const d=Math.abs(Math.log(q.ratio*bh/bw));
    const field=atob(q.field);
    let mass=0,sides=0;
    for(let i=0;i<field.length;i++)if(field.charCodeAt(i)){
      mass++;
      if((i&127)<2||(i&127)>125||i<256||i>=16128)sides++;
    }
    const cost=.62*d+Math.max(0,.25-mass/16384)+2*sides/Math.max(1,mass);
    options.push({v,k,ratio:q.ratio,cost,rank:cost-.115*gumbel()});
  }
  const {v,k,ratio}=options.sort((a,b)=>a.rank-b.rank)[0],fields=bank.fields[name][v];
  const size=Math.max(bw,bh),w=size*Math.min(1,ratio),h=size*Math.min(1,1/ratio);
  const gap=.31;
  const side=[sign>0?right+w/2+gap:left-w/2-gap,bottom-h/2];
  const together=[sign*bx,by];
  const mix=mode==='apart'||role==='side'?0:strength;
  const pos=side.map((x,i)=>x+(together[i]-x)*mix);
  function envelope([x,y]){
    const l=Math.min(left,x-w/2),r=Math.max(right,x+w/2);
    const t=Math.min(top,y-h/2),b=Math.max(bottom,y+h/2);
    return {cx:(l+r)/2,cy:(t+b)/2,w:r-l,h:b-t};
  }
  // One magnification across interventions. Both layouts share pose, size and palette.
  const span=envelope(pos),wide=envelope(side),joint=envelope(together);
  const unit=Math.min(169,840/Math.max(wide.w,joint.w),826/Math.max(wide.h,joint.h));
  const cx=512+(draw()-.5)*44,cy=549+(draw()-.5)*34;
  const screen=([x,y])=>[cx+(x-span.cx)*unit,cy+(y-span.cy)*unit];
  const factor=232/Math.max(right-left,bottom-top);
  const key=(Math.floor(draw()*0x7fffffff)>>>0);
  const person={kind:'actor',name:'person',term:'person',id:posture.image,key:seed,
    xy:screen(mid),scale:unit/factor,center:mid.map(t=>factor*t),ink:'#4384bd',ops:[],
    joints:joints.map(q=>q.map(t=>factor*t))};
  const prop={kind:'pair object',name,category:name,term:name,key:key-16*((key>>>4)%3)+16*k,ops:[],
    xy:screen(pos),scale:size*unit/240,
    photo:{view:v,t:draw(),sources:fields.sources,ratio:fields.ratio,tint:null,theta:0,flip:sign<0}};
  p.objects=[prop,person];p.cluster=null;p.applied=false;
  p.tandem={mode,query,active:true,source:r.image,person:posture.image,
    sample:r.object,n:db.n,site,goal,unit,mix,sign,side,together,pos,
    candidates:candidates.slice(0,4).map(c=>[c.r.image,c.cost,c.rank]),
    slots:options.map(o=>[3*o.v+o.k,o.cost,o.rank]),slot:3*v+k,photo:fields.sources[k].image};
}
function tandemDisplay(p){
  const t=p.tandem,el=$('teamResult');
  $('join').disabled=!t.active||t.mode!=='tandem'||t.query.role==='side';
  if(!t.active){el.textContent='Using the original scene plan.';return}
  const figure=p.tailor.people[0];
  el.textContent=t.query.role+' · '+t.query.name+' · '+t.n+' training pairs. Layout '+t.source+
    ' · pose '+t.person+' · figure '+(figure?.credit.image_id??'—')+' · object '+t.photo+
    '. Relative placement '+Math.round(t.mix*100)+'%.';
}
