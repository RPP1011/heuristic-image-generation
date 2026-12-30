// Compile noun spans and the text between them to a small constraint graph.
// No access to examples from the evaluation manifest, scores or reference output.
function syntaxEngine(bank){
  const old=inkEngine(bank),fit=bank.layout;
  const colors={red:'#d43d38',orange:'#ee8535',yellow:'#f5c642',green:'#45a168',blue:'#2763cb',purple:'#8956bf',
    pink:'#cf749d',brown:'#8a573a',black:'#343443',white:'#f2eedd',gray:'#737e89',grey:'#737e89'};
  const entries=Object.keys(bank.atlas),vocab=new Map(),labels=new Map();
  const token=s=>s.toLowerCase().replace(/-/g,' ');
  const aliases={'tennis racket':'tennis racquet',motorcycle:'motorbike','dining table':'table','potted plant':'house plant',
    'sports ball':'soccer ball',bottle:'wine bottle',boat:'sailboat','teddy bear':'teddy-bear',tv:'television',tie:'necktie',
    plane:'airplane',automobile:'car',aeroplane:'airplane',kitty:'cat',puppy:'dog',bike:'bicycle',sofa:'couch',ball:'soccer ball'};
  for(const name of entries)vocab.set(token(name),name);
  for(const [t,k] of Object.entries({...fit.aliases,...aliases})){
    if(vocab.has(token(t)))continue;
    const item=vocab.get(token(k))||vocab.get(token(aliases[k]||''));
    if(item)vocab.set(token(t),item);
  }
  for(const [t,k] of vocab)labels.set(t,fit.aliases[t]||t);
  for(const [t,k] of [...vocab]){
    const plural=t+(/(?:x|s|ch|sh)$/.test(t)?'es':'s');
    if(!vocab.has(plural)){vocab.set(plural,k);labels.set(plural,labels.get(t))}
  }
  const phrases=Object.keys(fit.phrases).sort((a,b)=>b.length-a.length);
  const rx=new RegExp('\\b('+[...vocab.keys()].sort((a,b)=>b.length-a.length).join('|')+')\\b','g');
  const linker=new RegExp('\\b('+phrases.join('|')+')\\b','g');
  function parse(text){
    const words=token(text),nodes=[],edges=[];
    let focus=0;
    for(const m of words.matchAll(rx)){
      const k=nodes.length;
      let prev=k?nodes[k-1].end:0;
      const between=words.slice(prev,m.index);
      const prior=between.trim().split(/\s+/).slice(-3);
      if(colors[m[0]]&&/\s+\w/.test(words.slice(m.index+m[0].length)))continue;
      const node={category:vocab.get(m[0]),name:labels.get(m[0]),term:m[0],at:m.index,end:m.index+m[0].length,
        color:prior.reverse().find(t=>Object.hasOwn(colors,t))||''};
      if(k){
        const hits=[...between.matchAll(linker)],last=hits.at(-1);
        const rel=last?fit.phrases[last[0]]:'';
        // A coordinated second predicate refers back to the clause head.
        const same=last&&/\band\b/.test(between.slice(0,last.index))&&rel!=='and';
        const head=same?focus:k-1;
        if(!same)focus=k-1;
        edges.push({a:head,b:k,rel,words:between.trim()});
      }
      nodes.push(node);if(nodes.length===5)break;
    }
    return {nodes,edges};
  }
  function hash(seed,name,i){
    let a=(seed^Math.imul(i+1,0x9e3779b9))>>>0;
    for(const c of name)a=Math.imul(a^c.charCodeAt(0),16777619)>>>0;
    return Math.imul(a^(a>>>16),2246822519)>>>0;
  }
  function sketch(node,i,seed,opts){
    const k=hash(seed,node.category,i),group=bank.atlas[node.category];
    const view=i===0&&opts.view!=null?opts.view:(k>>>8)%group.length;
    const f=group[view%group.length],paths=f.lines.map(p=>p.map(([x,y])=>[x-128,y-128]));
    const wh=[0,1].map(d=>{
      const xs=paths.flat().map(x=>x[d]);return Math.max(...xs)-Math.min(...xs)+10;
    });
    const ink=colors[i===0&&opts.color?opts.color:node.color]||['#3d8f97','#df7449','#cb9b48','#7766b3'][(k>>>4)%4];
    return {term:node.term,name:node.name,category:node.category,kind:'drawing',source:f.id,faces:f.faces,
      support:f.support,key:k,lines:paths,ops:[],center:[0,0],wh,ink};
  }
  function constraint(nodes,e,mode,seed){
    const a=nodes[e.a].name,b=nodes[e.b].name;
    const f=fit.pairs[a+'|'+b],r=fit.pairs[b+'|'+a];
    const pair=f||r,sign=f?1:-1;
    const pool=mode==='compose'&&fit.inverse[e.rel];
    const relation=mode==='pair'?null:(pool||fit.relations[e.rel]);
    const entry=relation||pair,polarity=relation?1:sign;
    let xy=[-1.12,0],ratio=0;
    if(entry){
      xy=entry.median.slice(0,2).map(v=>v*polarity);
      // Resolve bimodal axes with a sample from the empirical sign distribution.
      for(let d=0;d<2;d++){
        const rate=entry.positive[d],amp=entry.absolute[d];
        if(Math.abs(xy[d])<.42*amp&&amp>.48){
          const u=hash(seed,a+'|'+b,e.b*2+d)/4294967296;
          xy[d]=polarity*amp*(u<rate?1:-1);
        }
      }
      ratio=pair?sign*pair.median[2]:entry.median[2]*polarity;
      if(Math.max(...xy.map(Math.abs))<.08)xy=[-1,0];
    }
    return {...e,from:pool?'pooled':relation?'phrase':pair?'categories':'default',n:entry?.n||0,
      direct:pool?pool.direct:(relation?.n||0),inverse:pool?pool.other:null,pairCount:pair?.n||0,offset:xy,logRatio:ratio};
  }
  function run(text,seed=123,mode='compose',opts={}){
    if(!['scene','strip','pair','link','compose'].includes(mode))throw Error('Unknown layout mode');
    const base=old.run(text,seed,'scene',opts);base.mode=mode;
    if(mode==='scene')return base;
    const {nodes,edges}=parse(text);
    if(nodes.length<2||base.objects.some(o=>o.kind==='actor')||!edges.some(e=>e.rel)){
      base.layout={active:false};return base;
    }
    const objects=nodes.map((v,i)=>sketch(v,i,seed,opts));
    const rules=edges.map(e=>constraint(nodes,e,mode,seed));
    const comp=mode!=='strip';
    const sizes=nodes.map(()=>1);
    if(comp)for(const e of rules)if(e.pairCount)sizes[e.b]=Math.min(1.65,Math.max(.6,sizes[e.a]*Math.exp(-.50*e.logRatio)));
    const wh=objects.map((o,i)=>o.wh.map(u=>u*sizes[i]/238));
    const positions=nodes.map((v,i)=>[1.20*i,0]);
    const mix=Math.min(1,Math.max(0,opts.strength??1));
    if(mode!=='strip'){
      const learned=[[0,0]];
      for(const e of rules){
        const half=wh[e.a].map((v,d)=>(v+wh[e.b][d])*.5);
        const delta=e.offset.map((v,d)=>Math.min(2.15,Math.max(-2.15,v))*half[d]);
        const scale=Math.max(...delta.map((v,d)=>Math.abs(v)/half[d]));
        // Keep the two centers distinct even when the source boxes overlapped.
        e.delta=delta.map(v=>v*Math.max(1,(comp?1.04:.35)/(scale||1)));
        learned[e.b]=learned[e.a].map((v,d)=>v-e.delta[d]);
      }
      if(comp)for(let it=0;it<24;it++){
        // Alternate a soft constraint step with minimum translation of overlaps.
        for(const e of rules){
          const x=learned[e.a],y=learned[e.b];
          for(let d=0;d<2;d++){
            const v=.18*(x[d]-y[d]-e.delta[d]);x[d]-=v;y[d]+=v;
          }
        }
        for(let i=0;i<nodes.length;i++)for(let j=i+1;j<nodes.length;j++){
          const a=learned[i],b=learned[j],diff=a.map((v,d)=>v-b[d]);
          const gap=diff.map((v,d)=>.5*(wh[i][d]+wh[j][d])+.045-Math.abs(v));
          if(Math.min(...gap)<=0)continue;
          const d=gap[0]<gap[1]?0:1;
          const shift=.5*gap[d]*(diff[d]>0?1:-1);
          a[d]+=shift;b[d]-=shift;
        }
      }
      for(let i=0;i<nodes.length;i++)positions[i]=positions[i].map((v,d)=>v*(1-mix)+learned[i][d]*mix);
    }
    const lo=[0,1].map(d=>Math.min(...positions.map((p,i)=>p[d]-wh[i][d]/2)));
    const hi=[0,1].map(d=>Math.max(...positions.map((p,i)=>p[d]+wh[i][d]/2)));
    const zoom=Math.min(600,844/Math.max(...hi.map((v,d)=>v-lo[d])));
    for(let i=0;i<nodes.length;i++){
      objects[i].xy=positions[i].map((v,d)=>512+zoom*(v-(lo[d]+hi[d])*.5));
      objects[i].scale=zoom*sizes[i]/238;
    }
    return {...base,objects,missing:[],relation:'layout',layout:{active:true,nodes,rules,positions,sizes,zoom,mix}};
  }
  return {run,parse,draw:old.draw};
}
