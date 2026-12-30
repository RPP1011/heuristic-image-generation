// Text evidence and placement are independent switches for the factorial comparison.
function grounding(evidence,solver,rig,land,forms){
  const directions=['left','right','above','below'];
  function predict(text){
    const words=text.toLowerCase().match(/[a-z0-9]+/g)||[];
    const tokens=new Set([...words,...words.slice(1).map((w,j)=>words[j]+' '+w)]);
    const rows=evidence.names.map((name,j)=>({name,bias:evidence.intercept[j],score:evidence.intercept[j],terms:[]}));
    for(const term of tokens){
      const hits=Object.hasOwn(evidence.terms,term)?evidence.terms[term]:[];
      for(let i=0;i<hits.length;i+=2){
        const r=rows[hits[i]],delta=hits[i+1];
        r.score+=delta;r.terms.push({term,delta});
      }
    }
    for(const r of rows){
      r.terms.sort((a,b)=>b.delta-a.delta);
      r.strongest=r.terms[0]?.delta||0;
    }
    return rows.sort((a,b)=>b.score-a.score);
  }
  function parse(text,useEvidence=true,selective=false){
    let graph;
    try{graph=solver.parse(text,{nearestRelation:useEvidence})}
    catch(e){
      if(!e.message.startsWith('No recognized'))throw e;
      graph={items:[],links:[],ignored:[text]};
    }
    if(!useEvidence)return graph;
    const rows=predict(text),added=[],removed=[];
    // Repeated synonyms can name a single instance. Preserve counts and explicit relations.
    const positions=new Map(),items=[],links=[];
    for(const [i,o] of graph.items.entries()){
      const edge=graph.links.find(e=>Math.max(e.s,e.t)===i);
      const adjacent=graph.items[i-1];
      const alias=adjacent&&edge?.term==='default'&&o.name===adjacent.name&&
        !o.color&&!adjacent.color&&o.term!==adjacent.term&&text.toLowerCase().split(/\s+/).join(' ').includes(adjacent.term+' '+o.term);
      // A sport used as a modifier of "player" need not name a visible ball.
      const score=rows.find(r=>r.name===o.name)?.score;
      const compound=graph.items.length>1&&score<evidence.threshold&&
        graph.items.some(t=>t!==o&&text.toLowerCase().includes(o.term+' '+t.term));
      if(alias||compound){removed.push({...o,reason:alias?'alias':'compound'});continue}
      const j=items.length;positions.set(i,j);items.push(o);
      if(!j)continue;
      if(edge&&positions.has(edge.s)&&positions.has(edge.t)){
        links.push({...edge,s:positions.get(edge.s),t:positions.get(edge.t)});
      }else links.push({s:j-1,t:j,r:'beside',term:'default'});
    }
    // Only add a missing class if a cue supports it. Keep inferred roles explicit.
    const known=items.length;
    const named=new Set(items.flatMap(o=>o.term.split(' ')));
    for(const r of rows){
      if(selective){
        // One implicit subject at most. Protect explicit multi-object requests.
        if(known>=2||added.length)break;
        if(known&&(r.score<0||r.strongest<350||named.has(r.terms[0]?.term)))continue;
      }
      if(items.length===4||added.length===2)break;
      if(r.score<evidence.threshold||r.strongest<125||items.some(o=>o.name===r.name))continue;
      if(items.length&&r.score<0&&r.strongest<350)continue;
      const i=items.length;
      items.push({name:r.name,color:null,term:r.terms[0].term,inferred:true});
      added.push(r.name);
      if(i)links.push({s:i-1,t:i,r:'beside',term:'inferred'});
    }
    return {items,links,ignored:graph.ignored,
      evidence:{added,removed,threshold:evidence.threshold,ranking:rows.filter((r,i)=>i<4||
        items.some(o=>o.name===r.name)||removed.some(o=>o.name===r.name))}};
  }
  // Work on actual extents after aspect fitting. A uniform similarity also moves all joints.
  function place(o,x,y,factor){
    const [a,b,w,h]=o.box;
    if(o.pose){
      const move=([u,v])=>[x+(u-a)*factor,y+(v-b)*factor];
      o.pose.origin=move(o.pose.origin);o.pose.joints=o.pose.joints.map(move);o.pose.scale*=factor;
    }
    o.box=[x,y,w*factor,h*factor];
  }
  function layout(p){
    const os=p.objects,es=p.links;
    if(!os.length)return 'empty';
    for(const o of os)o.before=o.box.slice();
    // Preserve an articulated contact, occlusion or container made by the original solver.
    if(os.some(o=>o.pose?.contact))return 'contact';
    const pair=es.find(e=>directions.includes(e.r));
    const floating=new Set(['beside','left','right','above','below']);
    const simple=es.every(e=>floating.has(e.r));
    const support=pair&&os.length===3&&es.find(e=>e.r==='on'&&e.t===2&&e.s===1);
    if(!simple&&!support)return 'constraint';
    const vertical=pair&&['above','below'].includes(pair.r);
    const core=support?os.slice(0,2):os.slice();
    const order=core.slice();
    if(pair&&['right','below'].includes(pair.r))[order[pair.s],order[pair.t]]=[order[pair.t],order[pair.s]];
    const overall=core.reduce((t,o)=>t+Math.log(o.box[2]*o.box[3]),0)/core.length;
    const weights=order.map(o=>{
      // Retain a fraction of learned size differences. Cap extreme dominance by one object.
      const area=o.box[2]*o.box[3],adj=o.inferred ? .74 : 1;
      const z=Math.min(.36,Math.max(-.36,(Math.log(area)-overall)*.17));
      return Math.exp(z)*adj/Math.sqrt(area);
    });
    const dims=order.map((o,i)=>[o.box[2]*weights[i],o.box[3]*weights[i]]);
    const gap=36;
    const span=j=>dims.reduce((t,d)=>t+d[j],0);
    const max=j=>Math.max(...dims.map(d=>d[j]));
    const avail=support?600:820;
    const space=gap*(order.length-1);
    const scale=vertical?Math.min(912/max(0),(avail-space)/span(1)):
        Math.min((912-space)/span(0),avail/max(1));
    const ground=Math.min(902,Math.max(816,1024*p.setting.horizon+192));
    const bottom=support?668:ground;
    let cursor=vertical?(support?356:494)-(span(1)*scale+space)/2:
        512-(span(0)*scale+space)/2;
    for(let i=0;i<order.length;i++){
      const [w,h]=dims[i].map(v=>v*scale);
      const x=vertical?512-w/2:cursor,y=vertical?cursor:bottom-h;
      place(order[i],x,y,scale*weights[i]);cursor+=(vertical?h:w)+gap;
    }
    if(support){
      const base=os[2],s=Math.min(936/base.box[2],460/base.box[3]);
      place(base,512-base.box[2]*s/2,bottom-.38*base.box[3]*s,s);
      base.depth=Math.min(os[0].depth,os[1].depth)-1;
    }
    return support?'shared support':vertical?'column':'baseline';
  }
  function run(text,seed,mode='combined',appearance='scale',edits={}){
    if(!['original','words','layout','combined','selective'].includes(mode))throw Error('Bad mode');
    const g=parse(text,['combined','words','selective'].includes(mode),mode==='selective');
    const p=g.items.length?rig.compose(g,text,seed,'contact'):{objects:[],links:[],seed,ignored:[text]};
    p.setting=land.infer(text,seed,'scene');
    forms.apply(p,appearance,edits);
    p.evidence=g.evidence;p.policy=mode;
    p.reflow=['layout','combined','selective'].includes(mode)?layout(p):'original';
    return p;
  }
  return {parse,predict,run};
}
if(typeof module!=='undefined')module.exports=grounding;
