// Retrieve box configurations, never source images or test captions.
function frameModel(db,engine,solver,rig,land){
  const base=bindingModel(db,engine,solver,rig,land);
  const {names,terms,postings,frames}=db.scenes;
  const byWord=new Map(terms.map((t,i)=>[t,i]));
  const unit=x=>((Math.imul(x^0x54ca301,2654435761)>>>0)+.5)/4294967296;
  const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
  const modes=['joint','roles','layout','frames','supplied','guided'];
  function boxes(id){
    const row=frames[id],out=[];
    for(let j=1;j<row.length;j+=5)
      out.push({name:names[row[j]],box:row.slice(j+1,j+5).map(v=>1024*v/255)});
    return out;
  }
  function search(text){
    const words=text.toLowerCase().match(/[a-z0-9]+/g)||[];
    const keys=new Set([...words,...words.slice(1).map((t,i)=>words[i]+' '+t)]);
    const scores=new Float32Array(frames.length),hits=[],used=[];
    for(const key of keys){
      const list=postings[byWord.get(key)];
      if(!list)continue;
      const w=Math.log((frames.length+1)/(1+list.length))*(key.includes(' ')?1.13:1);
      used.push([key,list.length,w]);
      for(const code of list){
        const id=code>>2;
        if(!scores[id])hits.push(id);
        scores[id]+=w*(1+.19*(code&3));
      }
    }
    hits.sort((a,b)=>scores[b]-scores[a]||a-b);
    const neighbors=hits.slice(0,96).map(id=>({id,source:frames[id][0],weight:(scores[id]/scores[hits[0]])**4,score:scores[id],boxes:boxes(id)}));
    const mass=neighbors.reduce((s,r)=>s+r.weight,0);
    const counts={};
    for(const row of neighbors){
      const seen=new Set();
      for(const {name,box:[x,y,w,h]} of row.boxes){
        if(seen.has(name))continue;
        counts[name]=(counts[name]||0)+row.weight*Math.min(1,.58+Math.sqrt(w*h)/510)/mass;
        seen.add(name);
      }
    }
    return {neighbors,counts,used};
  }
  function supplied(spec){
    if(typeof spec!=='string')throw Error('Supply a plan explicitly.');
    const tokens=spec.toLowerCase().split('|').map(t=>t.trim());
    if(!spec.trim()||spec.trim()==='-')return {items:[],links:[],ignored:[]};
    if(tokens.length%2!==1||tokens.length>7)throw Error('Use up to four nouns separated by | relation |');
    const items=[],links=[];
    const allowed=['left','right','above','below','beside','on','inside','ride','wear','eat','hold','front','behind','chase','pull','near'];
    for(let j=0;j<tokens.length;j+=2){
      const term=tokens[j],prefix=term.split(' ')[0];
      const color=Object.hasOwn(engine.colors,prefix)&&!names.includes(term)?prefix:null;
      const name=color?term.slice(prefix.length+1):term;
      if(!names.includes(name))throw Error('Unknown category '+name);
      const t=items.length;
      if(t){
        const label=tokens[j-1],reverse=label.startsWith('<');
        const r=reverse?label.slice(1):label;
        if(!allowed.includes(r))throw Error('Unknown relation '+r);
        links.push({s:reverse?t:t-1,t:reverse?t-1:t,r:r==='near'?'beside':r,term:r==='near'?'default':'supplied'});
      }
      items.push({name,color,term:name});
    }
    return {items,links,ignored:[]};
  }
  function complete(g,query,text){
    const {counts,neighbors}=query;
    if(neighbors.length<8)return g;
    const items=[],links=[],indices=[];
    const lower=text.toLowerCase();
    for(const [i,o] of g.items.entries()){
      const mass=counts[o.name]||0;
      if(o.inferred&&mass<.10)continue;
      if(mass<.025&&!o.color&&o.name!==o.term&&g.items.length>1&&
         ['glass','glasses','orange','table','ball','player','bike','board'].includes(o.term))continue;
      indices.push(i);items.push(o);
    }
    const weights=Object.entries(counts).sort((a,b)=>b[1]-a[1]);
    const known=items.length;
    for(const [name,w] of weights){
      if(items.length>=4||items.length-known>=2)break;
      if(items.some(o=>o.name===name))continue;
      if(w<(known?name==='person'?.82:.57:.42))continue;
      items.push({name,color:null,term:name,inferred:true,weight:w});indices.push(-1);
    }
    const riders=['horse','elephant','bicycle','motorcycle','surfboard','skateboard','snowboard','skis'];
    for(let i=1;i<items.length;i++){
      const a=indices[i-1],b=indices[i],edge=g.links.find(e=>Math.min(e.s,e.t)===a&&Math.max(e.s,e.t)===b);
      if(edge&&!['inferred','default'].includes(edge.term)){
        links.push({...edge,s:edge.s===a?i-1:i,t:edge.t===b?i:i-1});continue;
      }
      let s=i-1,t=i,r='beside';
      if(items[t].name==='person'&&items[s].name!=='person')[s,t]=[t,s];
      if(items[s].name==='person'){
        if(riders.includes(items[t].name)&&/\b(rid\w*|cycl\w*|skat\w*|ski\w*|surf\w*|snowboard\w*|mounted)\b/.test(lower))r='ride';
        else if(/\b(hold\w*|carry\w*|using|swing\w*)\b/.test(lower)&&items[t].name!=='person')r='hold';
      }
      links.push({s,t,r,term:r==='beside'?'default':'frame'});
    }
    return {...g,items,links};
  }
  // Each training box is used once. Rank complete assignments by text and shape,
  // rejecting explicit direction reversals. Keep fitted appearance ratios.
  function match(p,query,seed,strength){
    const os=p.objects,rows=[];
    if(!os.length||p.interaction.active||p.binding.seat||p.support.active)
      return {reason:'Empty scene or registered contact'};
    for(const row of query.neighbors){
      let best;
      function assign(j,used,choice,loss){
        if(best&&loss>=best.loss)return;
        if(j===os.length){
          for(const e of p.links){
            const [a,b]=[choice[e.s],choice[e.t]];
            const dx=a[0]-b[0],dy=a[1]-b[1];
            if(({left:dx>=0,right:dx<=0,above:dy>=0,below:dy<=0,on:dy>=0,ride:dy>=0})[e.r])return;
            if(e.r==='beside'&&Math.abs(dx)<.29*(a[2]+b[2]))loss+=1.3;
          }
          if(!best||loss<best.loss)best={choice,loss};return;
        }
        const [x,y,w,h]=os[j].box;
        for(const [k,box] of row.boxes.entries()){
          if(used&(1<<k)||box.name!==os[j].name)continue;
          const [u,v,a,b]=box.box;
          const err=Math.abs(Math.log((w/h)/(a/b)))+.36*Math.abs(Math.log(a*b/(w*h)))+
            .74*Math.hypot(u-x-w/2,v-y-h/2)/1024;
          assign(j+1,used|(1<<k),[...choice,box.box],loss+err);
        }
      }
      assign(0,0,[],0);
      if(!best)continue;
      const noise=-Math.log(-Math.log(unit(seed^Math.imul(row.source,3571))));
      rows.push({...best,source:row.source,score:Math.log(row.weight)-1.65*best.loss/os.length+.22*noise});
    }
    rows.sort((a,b)=>b.score-a.score);
    if(!rows.length)return {reason:'No compatible configuration'};
    const best=rows[0];
    const amount=strength*(rows.length>=5?1:.65);
    const before=os.map(o=>o.box.slice());
    for(const [j,o] of os.entries()){
      const [x,y,w,h]=o.box,[u,v,a,b]=best.choice[j];
      const scale=clamp(Math.sqrt((a*b)/(w*h)),.48,1.65)**amount;
      const size=[w*scale,h*scale];
      const factor=Math.min(1,996/Math.max(...size))*scale;
      const corner=[u,v].map((z,d)=>{
        const side=d?h:w,start=(d?y:x)+side*.5;
        return clamp(start+(z-start)*amount-side*factor*.5,12,1012-side*factor);
      });
      o.box=[...corner,w*factor,h*factor];
      if(o.pose){
        const move=([i,j])=>[corner[0]+factor*(i-x),corner[1]+factor*(j-y)];
        o.pose.origin=move(o.pose.origin);o.pose.joints=o.pose.joints.map(move);o.pose.scale*=factor;
      }
    }
    return {candidates:rows.length,source:best.source,before,target:best.choice,amount,loss:best.loss};
  }
  function run(text,seed,mode='frames',opts={}){
    if(!modes.includes(mode))throw Error('Unknown frame policy');
    const manual=['supplied','guided'].includes(mode),layout=['layout','frames','guided'].includes(mode);
    const q=layout||['roles','frames'].includes(mode)?search(text):null;
    const transform=g=>manual?supplied(opts.spec):['roles','frames'].includes(mode)?complete(g,q,text):g;
    const p=base.run(text,seed,'joint',{...opts,graphTransform:transform});
    const info=p.frame={mode};
    if(manual)info.spec=opts.spec;
    if(q){
      info.terms=q.used;
      info.votes=Object.entries(q.counts).sort((a,b)=>b[1]-a[1]).slice(0,12);
      info.neighbors=q.neighbors.slice(0,6).map(r=>({image:r.source,score:r.score}));
    }
    if(layout)info.transfer=match(p,q,seed,clamp(opts.mix??.68,0,1));
    return p;
  }
  return {...base,run,search,supplied};
}
