// Relational composition over a frozen foreground generator.
function planner(model,engine){
  const lex={...engine.lex,...model.lex};
  const passive={'held by':'hold','carried by':'hold','pulled by':'pull','ridden by':'ride',
    'worn by':'wear','chased by':'chase','followed by':'chase','eaten by':'eat',
    'containing':'inside','contains':'inside','supporting':'on'};
  const connectors={...model.relations,...passive,'within':'inside','at the left of':'left','at the right of':'right'};
  const has=(a,k)=>Object.hasOwn(a,k);
  const clip=(x,a,b)=>Math.max(a,Math.min(b,x));
  // Greedy noun spans plus explicit modifiers. Avoid turning verbs into extra people.
  function parse(text,options={}){
    const words=text.toLowerCase().match(/[a-z]+|[0-9]+/g)||[];
    const items=[],links=[],used=new Set(),mentions=[];
    const mark=(i,j)=>{for(let k=i;k<j;k++)used.add(k)};
    function span(i,dict,max=4){
      for(let j=Math.min(words.length,i+max);j>i;j--){
        const term=words.slice(i,j).join(' ');
        if(has(dict,term))return {i,j,term,value:dict[term]};
      }
    }
    for(let i=0,last=0;i<words.length&&items.length<4;i++){
      const m=span(i,lex);
      if(!m)continue;
      if(m.term==='orange'&&span(m.j,lex))continue;
      let count=1,color=null;
      for(let j=i-1;j>=Math.max(last,i-3);j--){
        const w=words[j];if(['and','or','with','beside','on','in','under','above','below','of'].includes(w))break;
        if(has(engine.colors,w)&&!color){color=w;used.add(j)}
        if(has(engine.numbers,w)||/^[1-4]$/.test(w)){count=engine.numbers[w]||Number(w);used.add(j)}
      }
      const ids=[];
      for(let j=0;j<count&&items.length<4;j++){
        ids.push(items.length);
        items.push({name:m.value,color,term:m.term});
      }
      mentions.push({...m,ids});mark(i,m.j);i=m.j-1;last=m.j;
    }
    if(!items.length)throw Error('No recognized subject. Choose a noun from the vocabulary.');
    for(let k=0;k<mentions.length;k++){
      const m=mentions[k];
      for(let j=1;j<m.ids.length;j++)links.push({s:m.ids[j-1],t:m.ids[j],r:'beside',term:'count'});
      if(!k)continue;
      const prev=mentions[k-1];
      let hit=null;
      for(let a=prev.j;a<m.i;a++){
        const match=span(a,connectors,m.i-a);
        if(!match)continue;
        // Resolve nested phrases by their right edge, then their length.
        const longer=!hit||match.j-match.i>hit.j-hit.i;
        if(!hit||(options.nearestRelation?
          match.j>hit.j||(match.j===hit.j&&longer):longer))hit=match;
      }
      let s=prev.ids.at(-1),t=m.ids[0],r=hit?.value||'beside';
      if(hit)mark(hit.i,hit.j);
      if(hit&&has(passive,hit.term))[s,t]=[t,s];
      links.push({s,t,r,term:hit?.term||'default'});
    }
    const ignored=words.filter((w,k)=>!used.has(k)&&!['an','a','the','and','of','is','are','being'].includes(w));
    return {items,links,ignored};
  }

  function prior(a,b,r){
    const p=model.stats[r]||model.stats['*'],pair=model.stats[a+'|'+b],hit=model.stats[r+'|'+a+'|'+b];
    const scale=pair?Math.min(.65,pair[0]/(pair[0]+18)):0;
    const base=[p[1],p[2],p[3]*(1-scale)+scale*(pair?.[3]||0)];
    const alpha=hit?hit[0]/(hit[0]+12):0;
    const estimate=base.map((v,i)=>v*(1-alpha)+alpha*(hit?.[i+1]||0));
    return {estimate,examples:hit?.[0]||0,predicateExamples:p[0],sizeExamples:pair?.[0]||0};
  }

  // Shared rendering constraints. The rules control uses neutral geometry
  // instead of the three learned values and still receives the predicate.
  function constraints(r,raw){
    let [dx,dy,z]=raw;
    z=clip(z,-1.07,1.07);
    const small=clip(z,-.95,-.23);
    const large=clip(z,.48,1.12);
    switch(r){
      case 'right':case 'left':
        return [(r==='left'?-1:1)*Math.max(1.14,dx),clip(dy,-.3,.3),z];
      case 'above':case 'below':
        return [clip(dx,0,.34),r==='above'?-1.14:1.14,z];
      case 'beside':return [-Math.max(dx,1.14),0,z];
      case 'on':return [clip(dx,0,.28),clip(dy,-1,-.7),small];
      case 'inside':return [clip(dx,0,.16),clip(dy,-.28,-.06),small];
      case 'ride':return [clip(dx,0,.26),clip(dy,-.78,-.40),clip(z,-.48,.22)];
      case 'wear':return [clip(dx,.12,.34),clip(dy,-.5,.42),large];
      case 'eat':return [clip(dx,.32,.72),-.36,large];
      case 'hold':return [clip(dx,.42,.82),clip(dy,-.6,.31),large];
      case 'front':case 'behind':return [clip(dx,.42,.72),r==='front'?.26:-.26,z];
      case 'chase':return [-Math.max(1.14,dx),0,z];
      case 'pull':return [Math.max(1.04,dx),0,z];
      default:return [-.88,clip(dy,-.36,.36),z];
    }
  }

  function compose(graph,seed,method='plan'){
    if(!['plan','rules','flat','learned'].includes(method))throw Error('Unknown compositor');
    // The same category receives the same shape on both sides of a role reversal.
    const objects=graph.items.map((o,i)=>{
      const slot=graph.items.slice(0,i).filter(p=>p.name===o.name).length;
      const key=(seed+Math.imul(slot,2654435761))>>>0;
      const label=(o.color?o.color+' ':'')+o.name;
      const p=engine.compose(label,key,{blind:true}).program[0];
      return {...o,key,label,ids:p.ids,ratio:p.box[2]/p.box[3],z:0,depth:0};
    });
    const links=graph.links.map(e=>{
      const src=objects[e.s],dst=objects[e.t], stats=prior(src.name,dst.name,e.r);
      const sign=['left','chase','beside'].includes(e.r)?-1:1;
      const [x,y,z]=stats.estimate;
      let rule=constraints(e.r,method==='rules'?[0,0,0]:stats.estimate);
      if(method==='flat')rule=[-1.14,0,0];
      if(method==='learned')rule=[sign*x,y,clip(z,-1.07,1.07)];
      return {...e,...stats,rule};
    });
    // The graph is a connected chain. Propagate log area and z-order.
    for(const e of links){
      const src=objects[e.s],dst=objects[e.t],f=e.s>e.t?1:-1;
      const back=['behind','hold','eat','wear'].includes(e.r)?-1:1;
      const [parent,child]=f>0?[dst,src]:[src,dst];
      child.z=clip(parent.z+f*e.rule[2],-1.25,1.25);
      child.depth=parent.depth+f*back;
    }
    for(const o of objects){
      const a=Math.sqrt(o.ratio);
      o.w=a*Math.exp(o.z);o.h=Math.exp(o.z)/a;
      o.x=0;o.y=0;
    }
    for(const e of links){
      const a=objects[e.s],b=objects[e.t];
      const bounded=!['flat','learned'].includes(method);
      if(bounded&&e.r==='inside'){
        const shrink=Math.min(.66*b.w/a.w,.73*b.h/a.h,1);
        a.w*=shrink;a.h*=shrink;
      }
    }
    for(const e of links){
      const a=objects[e.s],b=objects[e.t];
      const [dx,dy]=e.rule;
      let x=dx*(a.w+b.w)/2,y=dy*(a.h+b.h)/2;
      if(method==='flat'){x=(e.s<e.t?-1:1)*Math.abs(x)}
      if(method!=='learned'&&(method==='flat'||['beside','chase','pull'].includes(e.r)))y=(b.h-a.h)/2;
      if(e.s<e.t){b.x=a.x-x;b.y=a.y-y}
      else{a.x=b.x+x;a.y=b.y+y}
    }
    const extent=(axis,size)=>{
      const lo=Math.min(...objects.map(o=>o[axis]-o[size]/2));
      const hi=Math.max(...objects.map(o=>o[axis]+o[size]/2));
      return [(lo+hi)/2,hi-lo];
    };
    const [cx,w]=extent('x','w'),[cy,h]=extent('y','h');
    const scale=Math.min(864/w,794/h);
    for(const o of objects){
      o.box=[512+(o.x-cx-o.w/2)*scale,491+(o.y-cy-o.h/2)*scale,o.w*scale,o.h*scale];
    }
    return {method,seed,objects,links,ignored:graph.ignored};
  }
  return {parse,prior,compose};
}
if(typeof module!=='undefined')module.exports=planner;
