// Bind color modifiers to local part masks, then optionally register a sitter.
// The renderer only sees captions, seeds, inherited training assets and user controls.
function bindingModel(db,engine,solver,rig,land){
  const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
  const vocab=new Set(Object.values(db.structures).flat().flatMap(s=>
      s.annotated.rows.map(r=>r.name)).filter(s=>s!=='other'));
  const lex={...engine.lex,...db.model.lex};
  const own=(obj,k)=>Object.hasOwn(obj,k);
  function words(text){
    return text.toLowerCase().match(/[a-z]+|[0-9]+/g)||[];
  }
  function span(w,i){
    for(let n=Math.min(4,w.length-i);n>0;n--){
      const k=w.slice(i,i+n).join(' ');
      if(own(lex,k))return {name:lex[k],len:n,term:k};
    }
  }
  function parse(text){
    // Do not let the glassware alias compete with an explicit eyewear cue.
    const raw=text.replace(/\b(with|wearing|in)\s+(?:(?:dark|round|sun|reading)\s+)?glasses\b/gi,'$1 spectacles');
    const w=words(raw),skip=new Set(),parts=[],nouns=[];
    for(let i=0;i<w.length;i++){
      if(!own(engine.colors,w[i]))continue;
      for(let n=Math.min(2,w.length-i-1);n>=1;n--){
        const literal=w.slice(i+1,i+1+n).join('_');
        const candidates=[literal,literal.replace(/s$/,''),literal.replace(/ed$/,''),literal.replace(/d$/,'')];
        const part=candidates.find(k=>vocab.has(k));
        if(!part)continue;
        parts.push({at:i,end:i+n+1,color:w[i],part,prefix:/ed$/.test(literal)});
        for(let j=i;j<=i+n;j++)skip.add(j);
        break;
      }
    }
    for(let i=0;i<w.length;i++){
      if(skip.has(i)||w[i]==='orange'&&span(w,i+1))continue;
      const m=span(w,i);
      if(m){nouns.push({...m,at:i});i+=m.len-1}
    }
    const edits=[];
    const supports=(o,k)=>db.structures[o.name]?.some(s=>s.annotated.rows.some(r=>r.name===k));
    for(const part of parts){
      const left=nouns.filter(o=>o.at<part.at).at(-1);
      const right=nouns.find(o=>o.at>=part.end);
      const prefix=right&&(part.prefix||(!left&&right.at===part.end));
      const o=prefix?right:left;
      if(o&&(supports(o,part.part)||part.prefix)){
        edits.push({...part,name:o.name,ordinal:nouns.filter(q=>q.name===o.name&&q.at<o.at).length});
      }else{
        for(let j=part.at;j<part.end;j++)skip.delete(j);
      }
    }
    // Removing a part phrase keeps the clause out of the legacy global tint search.
    let clean=skip.size?w.filter((_,i)=>!skip.has(i)).join(' ').replace(/(?:\s+(?:with|a|an|and))+$/,''):raw;
    return {clean,edits};
  }
  const cache=new Map();
  async function labels(src){
    if(!cache.has(src.id))cache.set(src.id,(async()=>{
      const image=new Image();image.src='data:image/png;base64,'+src.annotated.labels;await image.decode();
      const c=document.createElement('canvas');c.width=c.height=256;
      const g=c.getContext('2d');g.drawImage(image,0,0,256,256);
      return g.getImageData(0,0,256,256).data;
    })());
    return cache.get(src.id);
  }
  // Color edits happen before the inverse deformation. Color and mask move together.
  function wrappedForm(bank,colors,render){
    return formModel(bank,colors,async(g,p,i,src)=>{
      await render(g,p,i,src);
      const o=p.objects[i];
      if(!o.modifiers)return;
      const map=await labels(src),frame=g.getImageData(0,0,256,256),d=frame.data;
      const lookup=new Map();
      for(const e of o.modifiers){
        e.pixels=0;
        const r=src.annotated.rows.find(r=>r.name===e.part);
        if(r)lookup.set(r.id,e);
      }
      for(let j=0;j<d.length;j+=4){
        if(d[j+3]<16)continue;
        const e=lookup.get(map[j]),color=colors[e?.color||o.baseColor];
        if(!color)continue;
        if(e)e.pixels++;
        const tone=.68*(.299*d[j]+.587*d[j+1]+.114*d[j+2]-128);
        for(let k=0;k<3;k++)d[j+k]=color[k]+tone;
      }
      g.putImageData(frame,0,0);
    });
  }
  const base=withRaster(wrappedForm)(db,engine,solver,rig,land);
  const shapes=base.mixed.models.contrast.shapes;
  function assign(p,edits){
    for(const e of edits){
      const id=p.objects.map((o,i)=>o.name===e.name?i:-1).filter(i=>i>=0)[e.ordinal];
      e.object=id;
      if(id===undefined||!own(db.structures,e.name))continue;
      const o=p.objects[id];
      if(!o.modifiers){o.baseColor=o.color;o.color=null;o.modifiers=[]}
      o.modifiers.push(e);
    }
  }
  // Only change views for a missing part or a support operation. The view menu wins.
  function changeView(o,id){
    if(id===o.form.view)return;
    const src=shapes[o.name][id],b=o.box,[x,y,w,h]=b;
    const k=Math.max(w,h)/Math.max(src.ratio,1),W=k*src.ratio,H=k;
    o.box=[clamp(x+(w-W)/2,0,1024-W),clamp(y+h-H,0,1024-H),W,H];
    o.form={...o.form,view:id,training:src.neighbors.length,variance:src.variance};
    o.selection={key:src.id,reason:'part visibility'};
    o.ids=[src.id];
  }
  function select(o,support,manual){
    if(manual||!o.form||!db.structures[o.name])return;
    let best=-Infinity,choice=o.form.view;
    const choices=shapes[o.name].map((src,i)=>{
      const rows=src.annotated.rows;
      const area=n=>rows.find(r=>r.name===n)?.area||0;
      const hits=(o.modifiers||[]).filter(e=>area(e.part)>0).length;
      const seat=support?Math.min(area('seat')/4000,1)+Math.min(area('leg')/1800,1)+Math.min(area('back')/4000,1):0;
      // Lower donor registration cost indicates that the part actually overlaps the donor.
      const alignment=-rows.reduce((s,r)=>s+r.area*r.costs[0],0)/rows.reduce((s,r)=>s+r.area,0);
      const score=4*hits+seat+alignment+(i===o.form.view ? .065 : 0);
      if(score>best){best=score;choice=i}
      return {i,hits,seat,alignment,score};
    });
    o.viewScores=choices;
    changeView(o,choice);
  }

  function run(text,seed,mode='joint',opts={}){
    if(!['joint','scope','seat','detail'].includes(mode))throw Error('Unexpected mode');
    const bind=['joint','scope'].includes(mode),seat=['joint','seat'].includes(mode);
    const {clean,edits}=bind?parse(text):{clean:text,edits:[]};
    const p=base.run(clean,seed,'detail',opts);
    p.binding={mode,clean,edits};
    assign(p,edits);
    const os=p.objects;
    const t=os.findIndex(o=>['chair','bench'].includes(o.name));
    const s=os.findIndex(o=>['person','cat','dog'].includes(o.name));
    const seated=seat&&s>=0&&t>=0&&os.length<=3&&
      /\b(sat|sit|sits|sitting|seated|lying|laying|sleeping|resting|perched)\b/i.test(clean)&&
      !/\b(behind|under|beside|next to|in front of)\s+(?:an? |the )?(?:chair|bench)\b/i.test(clean);
    for(const [i,o] of os.entries()){
      if(o.modifiers||seated&&i===t)select(o,seated&&i===t,i===os.findIndex(a=>a.form)&&opts.view!=null);
    }
    if(seated){
      const o=os[t];
      o.form.mode='cutout';
      p.binding.seat={s,t,name:o.name,subject:os[s].name,view:o.form.view,
        shift:opts.shift??0,pressure:opts.pressure??0,zoom:opts.zoom??1,pan:opts.pan??[0,0]};
      p.interaction={active:false,reason:'Placed against seat label.'};
      p.support={active:false,mode:'contact',reason:'Using seat label.'};
    }
    return p;
  }
  async function arrange(p){
    const a=p.binding.seat,os=p.objects,sitter=os[a.s],surface=os[a.t];
    const src=shapes[surface.name][surface.form.view],map=await labels(src);
    const seat=src.annotated.rows.find(r=>r.name==='seat').id;
    const xs=[],ys=[];
    for(let i=0;i<65536;i++)if(map[4*i]===seat){xs.push(i%256);ys.push(i>>8)}
    for(const x of [xs,ys])x.sort((a,b)=>a-b);
    function q(v,f){return (v[Math.floor(v.length*f)]+.5-20.48)/215.04}
    const u=clamp((surface.form.flip?1-q(xs,.5):q(xs,.5))+a.shift,.16,.84);
    const v=clamp(q(ys,.88)+a.pressure,.16,.85);
    const W=src.ratio,H=1,span=(q(xs,.97)-q(xs,.03))*W;
    const cx=u*W,cy=v;
    a.site=[u,v];a.width=span;
    const boxes=new Map([[a.t,[0,0,W,H]]]);
    let person=null;
    if(sitter.pose){
      const modes=db.atlas.models.sit.modes;
      const ranks=modes.map((m,i)=>{
        const pts=m.p;
        const foot=(pts[11][1]+pts[12][1])/2;
        const knee=(pts[9][1]+pts[10][1])/2;
        const score=Math.abs(foot-.92)+Math.abs(knee-.06)-.13*Math.log(1+m.lift)+.15*((sitter.key+i*57)%101)/101;
        return {i,score};
      }).sort((l,r)=>l.score-r.score);
      const idx=ranks[0].i,z=modes[idx].p;
      const scale=clamp(span*.81,.39,.63);
      const origin=[cx,cy-.04*scale];
      const pts=z.map(([x,y])=>[origin[0]+scale*x,origin[1]+scale*y]);
      const ext=[0,1].map(d=>[Math.min(...pts.map(x=>x[d]))-.32*scale,Math.max(...pts.map(x=>x[d]))+.33*scale]);
      boxes.set(a.s,[ext[0][0],ext[1][0],ext[0][1]-ext[0][0],ext[1][1]-ext[1][0]]);
      person={pts,origin,scale,idx};a.sitMode=idx;
    }else{
      const aspect=sitter.box[2]/sitter.box[3];
      const w=Math.min(.84*W,clamp(span*.86,.38,.98),.60*aspect);
      boxes.set(a.s,[cx-w*.5,cy-w/aspect,w,w/aspect]);
    }
    for(const [i,o] of os.entries())if(!boxes.has(i)){
      const ratio=o.box[2]/o.box[3],w=Math.min(.55*W,ratio*.72);
      boxes.set(i,[W+.08,1-w/ratio,w,w/ratio]);
    }
    const b=[...boxes.values()];
    const extent=[0,1].map(d=>[Math.min(...b.map(x=>x[d])),Math.max(...b.map(x=>x[d]+x[d+2]))]);
    const [[l,r],[top,bot]]=extent;
    const k=Math.min(942/(r-l),922/(bot-top),Math.max(570,Math.min(820,1.24*Math.max(...surface.box.slice(2))))*a.zoom/Math.max(W,1));
    const dx=clamp(512-(l+r)*.5*k+a.pan[0]*1024,25-l*k,999-r*k);
    const dy=clamp(915-bot*k+a.pan[1]*1024,28-top*k,990-bot*k);
    const move=([x,y])=>[dx+x*k,dy+y*k];
    for(const [i,box] of boxes){
      const o=os[i],old=o.box;
      o.before=old;
      o.box=[...move(box),k*box[2],k*box[3]];
      if(i===a.s&&person){
        o.pose={...o.pose,origin:move(person.origin),scale:k*person.scale,
          joints:person.pts.map(move),contact:{type:'seat',target:a.t},verb:'sit',mode:person.idx};
      }else if(o.pose){
        const factor=o.box[2]/old[2];
        const adjust=([x,y])=>[o.box[0]+factor*(x-old[0]),o.box[1]+factor*(y-old[1])];
        o.pose.origin=adjust(o.pose.origin);o.pose.joints=o.pose.joints.map(adjust);o.pose.scale*=factor;
        o.pose.contact=null;
      }
      o.depth=i===a.s?2:i===a.t?0:1;
    }
    a.contact=move([cx,cy]);
  }
  async function draw(p){
    if(p.objects.length&&p.binding.seat)await arrange(p);
    return base.draw(p);
  }
  return {...base,run,draw,parse};
}
