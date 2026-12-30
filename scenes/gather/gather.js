// The group operator composes existing drawings. Count cues are explicit.
// The relative sizes, spacing and arrangement are fitted to instance annotations.
function gatherEngine(bank){
  const old=habitatEngine(bank),rules=bank.groups;
  const aliases={bike:'bicycle',kitty:'cat',puppy:'dog',plane:'airplane',automobile:'car',sofa:'couch',doughnut:'donut'};
  const spans=new Map();
  for(const [word,name] of Object.entries({...Object.fromEntries(Object.keys(bank.atlas).map(k=>[k,k])),...aliases})){
    spans.set(word,{name,many:false});
    const plural=({sheep:'sheep',mouse:'mice',knife:'knives',broccoli:'broccoli',scissors:'scissors'}[word]||
        (word.endsWith('y')&&!/[aeiou]y$/.test(word)?word.slice(0,-1)+'ies':word+(/(x|s|ch|sh)$/.test(word)?'es':'s')));
    if(plural!==word)spans.set(plural,{name,many:true});
  }
  for(const term of ['people','men','women','boys','girls','children','players','runners','skiers','surfers','cyclists','riders','persons','bikers']){
    spans.set(term,{name:'person',many:true});
  }
  const pattern=new RegExp('\\b('+[...spans.keys()].sort((a,b)=>b.length-a.length).join('|')+')\\b','g');
  const numbers={one:1,two:2,three:3,four:4,five:5,six:6,pair:2,couple:2};
  function target(text,force){
    const options=[];
    text=text.toLowerCase().replace(/-/g,' ');
    for(const m of text.matchAll(pattern)){
      const {name,many}=spans.get(m[0]);
      if(/(?:\bno|\bwithout|\bzero)\s+$/.test(text.slice(0,m.index)))continue;
      const left=text.slice(0,m.index).split(/[.,;]|\b(?:and|or|while|beside|with|behind|on|near|in)\b/).pop();
      const words=(left.match(/[a-z]+|\d+/g)||[]).slice(-4);
      const cue=words.slice().reverse().find(w=>Object.hasOwn(numbers,w)||/^\d+$/.test(w)||/^(herd|flock|group|crowd|bunch|pile|row|cluster|collection|some|few|several|many)$/.test(w));
      const exact=numbers[cue]||Number(cue)||0;
      if(!force&&(exact===1||(!many&&!cue)||exact>6||cue==='0'))continue;
      const prior=rules.counts[name]||{};
      let n=exact;
      if(!n){
        const lo=cue==='many'?5:cue?3:2;
        n=Array.from({length:7-lo},(_,i)=>lo+i).sort((a,b)=>(prior[b]||0)-(prior[a]||0))[0];
      }
      options.push({name,term:m[0],at:m.index,n:force||n,explicit:!!exact,cue:cue||'plural',prior,
                    color:words.find(w=>/^(red|orange|yellow|green|blue|purple|pink|brown|black|white|gray)$/.test(w))});
    }
    return options.sort((a,b)=>Number(b.explicit)-Number(a.explicit))[0];
  }
  function layout(q,seed,mode,opts){
    const n=q.n,models=rules.models;
    const random=sceneRng((Math.imul(seed,2654435761)^(opts.groupSeed||0))>>>0);
    const name=mode==='pooled'||!models[q.name+'|'+n]?'*':q.name;
    const rows=models[name+'|'+n],support=rows.reduce((s,r)=>s+r.weight,0);
    function sample(){
      let z=random()*support;
      return Math.max(0,rows.findIndex(r=>(z-=r.weight)<0));
    }
    const a=sample(),b=sample(),mix=.22*random(),mirror=random()<.5?-1:1;
    const points=rows[a].points.map((p,i)=>p.map((v,d)=>(d===0?mirror:1)*(v+mix*(rows[b].points[i][d]-v))));
    if(mode==='grid'){
      const cols=Math.ceil(Math.sqrt(n)),k=Math.ceil(n/cols);
      for(let i=0;i<n;i++)points[i]=[1.08*(i%cols-(Math.min(n-Math.floor(i/cols)*cols,cols)-1)/2),1.08*(Math.floor(i/cols)-(k-1)/2),1];
    }
    const before=points.map(p=>p.slice());
    const gap=opts.separation??.82;
    if(mode!=='raw'&&mode!=='grid'){
      for(let j=0;j<22;j++)for(let i=0;i<n;i++)for(let k=0;k<i;k++){
        const u=points[k],v=points[i];
        const dx=u[0]-v[0],dy=u[1]-v[1],d=Math.hypot(dx,dy);
        const shift=(gap*(u[2]+v[2])*.5-d)*.5;
        if(shift<=0)continue;
        const sx=d?shift*dx/d:shift,sy=d?shift*dy/d:0;
        u[0]+=sx;v[0]-=sx;u[1]+=sy;v[1]-=sy;
      }
    }
    const lo=[0,1].map(d=>Math.min(...points.map(p=>p[d]-p[2]/2)));
    const hi=[0,1].map(d=>Math.max(...points.map(p=>p[d]+p[2]/2)));
    const span=Math.max(...hi.map((v,d)=>v-lo[d]));
    const unit=points.map(p=>[(p[0]-(lo[0]+hi[0])/2)/span,(p[1]-(lo[1]+hi[1])/2)/span,p[2]/span]);
    return {pool:mode==='grid'?'grid':name,support,indices:[a,b],mix,mirror,before,points,unit,gap};
  }
  function run(text,seed=123,mode='gather',opts={}){
    if(!['habitat','grid','pooled','raw','gather'].includes(mode))throw Error('Unknown grouping mode');
    if(opts.count!=null&&(!Number.isInteger(opts.count)||opts.count<2||opts.count>6))throw Error('Choose 2 to 6 members');
    const p=old.run(text,seed,'habitat',opts);
    if(mode==='habitat')return p;
    p.mode=mode;
    const q=target(p.background.subject,opts.count);
    if(!q)return p;
    const matched=o=>o.name===q.name||o.category===q.name||o.term===q.term;
    const original=p.objects.filter(matched),rest=p.objects.filter(o=>!matched(o));
    if(!original.length&&rest.length&&q.name!=='person')return p;
    // Avoid breaking a posed person/hand attachment.
    if(p.selection?.rule||rest.some(o=>o.kind==='actor'))return p;
    const members=[];
    for(let i=0;i<q.n;i++){
      const request=q.name==='person'?p.background.subject.replace(q.term,'people')+' person':(q.color?q.color+' ':'')+q.name;
      const item=old.run(request,(seed+Math.imul(14983,i))>>>0,'inlay',opts).objects.find(matched);
      const member=item||original[i%original.length];
      if(!member||(!member.lines&&member.kind!=='actor'))return p;
      members.push({...member,member:i});
    }
    const fit=layout(q,seed,mode,opts);
    const span=rest.length&&original.length?Math.min(670,Math.max(300,Math.max(...original.map(o=>o.scale*240))*1.17)):866;
    const origin=[0,1].map(d=>rest.length&&original.length?Math.min(1000-span/2,Math.max(24+span/2,
      original.reduce((a,o)=>a+o.xy[d],0)/original.length)):512);
    for(const o of members){
      const [x,y,size]=fit.unit[o.member];
      o.xy=[origin[0]+x*span,origin[1]+y*span];
      o.scale=size*span/240;
    }
    p.cluster={...q,...fit,span,origin};
    p.objects=rest.concat(members.sort((a,b)=>a.xy[1]-b.xy[1]));
    return p;
  }
  return {run,draw:old.draw,layout};
}