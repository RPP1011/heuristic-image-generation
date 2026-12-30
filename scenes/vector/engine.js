// The same deterministic renderer is used in the offline studio and the evaluation.
function createEngine(bank) {
  const names = Object.keys(bank).sort();
  const lex = Object.fromEntries(names.map(k=>[k,k]));
  const numbers = {one:1,two:2,three:3,four:4};
  Object.assign(lex, {'computer keyboard':'keyboard','computer mouse':'mouse','tv remote':'remote',
    'hair dryer':'hair drier',people:'person',knives:'knife',puppy:'dog',kitten:'cat',sofa:'couch',
    plane:'airplane',motorbike:'motorcycle',television:'tv',bike:'bicycle'});
  for (const [word,name] of Object.entries(lex)) {
    lex[word+'s']=name;
    if(/(?:s|sh|ch|x)$/.test(word)) lex[word+'es']=name;
  }
  const colors = {red:[206,49,38],green:[41,158,71],blue:[47,103,216],yellow:[247,202,28],
    purple:[139,65,175],orange:[235,112,25],black:[44,43,47],white:[226,225,220],brown:[136,77,43],
    pink:[242,119,165],teal:[15,154,146],gray:[136,136,138]};
  function parse(text) {
    text=text.toLowerCase().trim().replace(/\.$/,'').replace(/\s+/g,' ')
      .replace(/^(?:(?:a|an) )?(?:photo|photograph|illustration|image|picture|drawing|shot) of /,'')
      .replace(/,\s*and\b/g,' and');
    const bg=text.match(/ on (?:a |an )?(\w+) (?:background|backdrop)$/);
    if(bg) {
      if(!Object.hasOwn(colors,bg[1])) throw Error('Unknown background color.');
      text=text.slice(0,bg.index);
    }
    const parts=text.split(/\b(?:to the )?(left of|right of|next to|beside|above|below|under|and|over)\b|,/);
    const items=[];
    let direction=null;
    for(let i=0; i<parts.length; i+=2){
      let rest=parts[i].trim().replace(/^(?:a|an|the) /,'');
      if(i && ['above','below','over','under','left of','right of'].includes(parts[i-1])) direction=parts[i-1];
      const prefix=rest.match(/^(one|two|three|four|[1-4]) /);
      const count=prefix ? numbers[prefix[1]]||Number(prefix[1]) : 1;
      if(prefix) rest=rest.slice(prefix[0].length);
      let color=null;
      if(!Object.hasOwn(lex,rest)) {
        const first=rest.split(' ')[0];
        if(Object.hasOwn(colors,first)) {color=first;rest=rest.slice(first.length+1);}
      }
      if(!Object.hasOwn(lex,rest)) throw Error('Unknown object “'+rest+'”. Choose from the vocabulary below.');
      for(let k=0;k<count;k++) items.push({name:lex[rest],color});
    }
    if(items.length>4 || direction && items.length!==2) throw Error('Use up to four objects or a relation between two objects.');
    return {items,direction,background:bg?.[1]||null};
  }

  function random(seed) {
    let a=seed>>>0;
    return ()=>{a=(Math.imul(a,1664525)+1013904223)>>>0;return a/4294967296;};
  }
  const clamp=(v,lo,hi)=>Math.max(lo,Math.min(v,hi));
  const rgb=v=>'rgb('+v.map(x=>Math.round(clamp(x,0,255))).join(',')+')';
  const lum=v=>.299*v[0]+.587*v[1]+.114*v[2];
  const dec=v=>Math.round(v*10)/10;
  function palette(c,source,target,tint) {
    const delta=lum(c)-lum(source);
    if(tint) {
      const k=clamp(delta/125,-.94,.9);
      return rgb(colors[tint].map(v=>v+(k>0?255-v:v)*k));
    }
    return rgb(c.map((v,j)=>v+.66*(target[j]-source[j])+.10*delta));
  }

  // Decode closed paths of variable length. The two ends share the same
  // piecewise-linear coordinate map at the join.
  function path(encoded, transform) {
    const raw=atob(encoded);
    let p=0,d='';
    while(p<raw.length){
      const n=raw.charCodeAt(p)+256*raw.charCodeAt(p+1); p+=2;
      for(let j=0;j<n;j++){
        const [x,y]=transform(raw.charCodeAt(p++),raw.charCodeAt(p++));
        d+=(j?'L':'M')+dec(x)+' '+dec(y);
      }
      d+='Z';
    }
    return d;
  }
  function sprite(family, params, name, tint, trace=false, blind=false) {
    const {axis,split}=family;
    const pair=[family.parts[params.a],family.parts[params.b+2]];
    const mean=pair[0].mean.map((v,j)=>(v+pair[1].mean[j])*.5);
    const joint=split+params.joint*Math.min(split,191-split);
    const shape=([s,t])=>{
      const u=s<split?s*joint/split:joint+(s-split)*(191-joint)/(191-split);
      const v=t+(t-95.5)*params.taper*(u-95.5)/95.5+params.bend*4*u*(191-u)/191/191;
      return axis?[v,u]:[u,v];
    };
    function transform(x,y) {return shape(axis?[y,x]:[x,y]);}
    let paths='';
    for(let i=0;i<2;i++){
      const part=pair[i], clip='edge'+name+'p'+i;
      const edge=path(part.layers[0][1],transform);
      const paint=trace?['#156965','#de8348'][i]:palette(part.layers[0][0],part.mean,mean,tint);
      paths+='<path d="'+edge+'" fill="'+paint+'" stroke="'+paint+'" stroke-width="1.25" fill-rule="evenodd"/>';
      if(!blind) {
        paths+='<defs><clipPath id="'+clip+'"><path clip-rule="evenodd" d="'+edge+'"/></clipPath></defs>';
        paths+='<g clip-path="url(#'+clip+')">';
        for(const [c,encoded] of part.layers.slice(1)) {
          const fill=trace?rgb((i?[222,131,72]:[21,105,101]).map(v=>v+(lum(c)-lum(part.mean))*.46)):palette(c,part.mean,mean,tint);
          paths+='<path d="'+path(encoded,transform)+'" fill-rule="evenodd" fill="'+fill+'" stroke="'+fill+'" stroke-width="1.25"/>';
        }
        paths+='</g>';
      }
    }
    return paths;
  }
  function params(name,seed,index) {
    const rng=random(seed ^ Math.imul(index+7,0x9e3779b9));
    for(let i=0;i<4;i++)rng();
    return {family:Math.floor(rng()*bank[name].length),a:Math.floor(rng()*2),b:Math.floor(rng()*2),
      joint:(rng()-.5)*.36,taper:(rng()-.5)*.16,bend:(rng()-.5)*9,ratio:Math.exp(.19*(rng()-.5)),flip:rng()<.5};
  }
  function compose(prompt,seed,options={}) {
    const scene=parse(prompt);
    const paper=scene.background?colors[scene.background]:[242,241,232];
    const dark=paper.map((c,i)=>c*.85+[2,4,7][i]);
    const n=scene.items.length;
    const vert=['above','below','over','under'].includes(scene.direction);
    const reverse=['below','under','right of'].includes(scene.direction);
    let svg='<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024" stroke-linejoin="round">';
    if(!options.clear) svg+='<defs><linearGradient id="back" x2=".15" y2="1"><stop stop-color="'+rgb(paper.map(c=>c*1.04))+'"/><stop offset=".65" stop-color="'+rgb(paper)+'"/><stop offset="1" stop-color="'+rgb(dark)+'"/></linearGradient><radialGradient id="cast"><stop stop-color="#162428" stop-opacity=".32"/><stop offset="1" stop-color="#162428" stop-opacity="0"/></radialGradient></defs><rect width="1024" height="1024" fill="url(#back)"/>';
    const program=[];
    for(const [i,item] of scene.items.entries()){
      const key=reverse?1-i:i;
      const cfg={...params(item.name,seed,i),...options.changes?.[i]};
      const family=bank[item.name][cfg.family];
      const pair=[family.parts[cfg.a],family.parts[cfg.b+2]];
      const ratio=Math.sqrt(pair[0].ratio*pair[1].ratio)*cfg.ratio;
      let [x,y,mw,mh]=n===1?[512,498,774,754]:n===2?(vert?[512,255+key*509,650,384]:[262+500*key,510,409,565]):n===3?[194+key*318,500,273,480]:[265+key%2*494,261+Math.floor(key/2)*492,390,370];
      const w=Math.min(mw,mh*ratio), h=w/ratio;
      if((n===2&&!vert)||n===3) y=742-h/2;
      if(!options.clear) svg+='<ellipse cx="'+x+'" cy="'+dec(y+h*.52)+'" rx="'+dec(w*.60)+'" ry="'+dec(h*.074+12)+'" fill="url(#cast)"/>';
      if(options.backgroundOnly || (options.only!==undefined && options.only!==i))continue;
      const sx=cfg.flip?-w:w;
      svg+='<g transform="translate('+dec(x-sx/2)+' '+dec(y-h/2)+') scale('+sx/191+' '+h/191+')">';
      svg+=sprite(family,cfg,i,item.color,options.trace,options.blind)+'</g>';
      program.push({...item,...cfg,axis:family.axis,split:family.split,ids:pair.map(p=>p.id),
        partAMass:pair[0].mass/(pair[0].mass+pair[1].mass),box:[x-w/2,y-h/2,w,h]});
    }
    return {svg:svg+'</svg>',program};
  }
  return {names,colors,compose,parse,lex,numbers};
}
if(typeof module!=='undefined') module.exports=createEngine;
