// Parts are learned from ordinary drawings, without any composite targets.
function assemblyEngine(bank){
  const base=strokeEngine(bank);
  const aliases={wheels:'wheels?',ears:'(?:(?:bunny|rabbit|cat|pig|panda) )?ears?',
    wings:'(?:(?:butterfly|bird|bat|angel) )?wings?',smile:'smil(?:e|ing face)|happy face',
    handle:'(?:cup |mug )?handle',dial:'clock hands|clock face'};
  function parse(text){
    const parts=[],t=text.toLowerCase().replace(/-/g,' ').replace(/\s+/g,' ');
    const split=t.match(/^(.+?)\b(?:with|wearing|on|sporting|having)\b(.+)$/);
    if(!split)return null;
    for(const phrase of split[2].split(/\band\b|,/)){
      const role=Object.keys(aliases).find(k=>new RegExp('\\b(?:'+aliases[k]+')\\b').test(phrase));
      if(!role)return null;
      const words=phrase.trim().split(/\s+/);
      const color=words.find(w=>Object.hasOwn(base.colors,w));
      const source=bank.parts[role].examples.find(r=>words.includes(r.name))?.name;
      parts.push({role,color,source});
    }
    const parsed=base.parse(split[1],'support');
    const exact=parsed.items.filter(o=>o.kind!=='analogy');
    if(exact.length)parsed.items=exact;
    return parsed.items.length===1&&parts.length<=3?{parts,parsed}:null;
  }
  // Positions are in a common coordinate system until the final crop.
  function points(o){
    const map=q=>q.map((x,i)=>(x-o.center[i])*o.scale+o.xy[i]);
    return o.ops.flatMap(a=>{
      let p=map(a.from),out=[p];
      for(const b of a.arcs){
        const q=map(b.to),dx=q[0]-p[0],dy=q[1]-p[1],v=bank.arcs[b.bend]||[.25,0,.5,0,.75,0];
        for(let i=0;i<6;i+=2)out.push([p[0]+dx*v[i]-dy*v[i+1],p[1]+dy*v[i]+dx*v[i+1]]);
        out.push(q);p=q;
      }
      return out;
    });
  }
  function bounds(ps){
    const x=ps.map(p=>p[0]),y=ps.map(p=>p[1]),l=Math.min(...x),t=Math.min(...y);
    return [l,t,Math.max(...x)-l,Math.max(...y)-t];
  }
  // Search only along the predicted normal. Find first contact with the
  // exterior envelope. The small overlap accounts for pen thickness.
  function join(parent,o,side){
    if(side==='inside')return;
    const k=['left','right'].includes(side)?0:1;
    const sign=['left','top'].includes(side)?-1:1;
    const child=points(o);
    let shift=-Infinity;
    for(const a of parent)for(const b of child){
      const gap=Math.abs(a[1-k]-b[1-k]);
      const d=sign*(a[k]-b[k])-Math.max(0,gap-3)*1.6;
      if(d>shift)shift=d;
    }
    o.correction=sign*(shift-6);
    o.xy[k]+=o.correction;
  }
  function run(text,seed=123,mode='contact',opts={}){
    if(!['contact','fixed','loose','body','prior'].includes(mode))throw Error('Unknown mode');
    const spec=mode==='prior'?null:parse(text);
    if(!spec)return {...base.run(text,seed,'support',opts),mode,applied:false};
    const p=base.run(text,seed,'support',{...opts,parsed:spec.parsed});
    p.mode=mode;p.request=spec.parts;p.applied=mode!=='body';
    if(!p.applied)return p;
    const host=p.objects[0];
    host.xy=[0,0];host.scale=1;
    const parent=points(host),[x,y,w,h]=bounds(parent);
    for(const [i,{role,color,source}] of spec.parts.entries()){
      const {examples,rules}=bank.parts[role];
      const pool=examples.filter(r=>!source||r.name===source);
      const key=(seed+1237*(i+1))>>>0;
      const entry=pool[key%pool.length];
      const parsed={items:[{name:entry.name,term:role,kind:'part',color,size:1}],missing:[],relation:'row'};
      const donor=base.run('',key,'support',{parsed,view:entry.view,variation:opts.variation}).objects[0];
      if(!color)donor.ink=({wheels:'#343642',smile:'#243142',dial:'#243142'})[role]||['#eb9860','#42a5ad','#eab548'][key%3];
      if(rules[0].side==='inside')donor.lineInk=donor.ink;
      for(const [j,ids] of entry.groups.entries()){
        const rule=rules[j],{side,box:[u,v,a,b]}=rule;
        const o={...donor,ops:ids.map(id=>donor.ops[id]),strokeIDs:ids,rule,part:i,
          center:[0,0],xy:[0,0],scale:1};
        // A detached open contour loses the boundary it shared with the
        // original host. Restore that seam on the outer stroke for paint.
        const rim=o.ops[0];
        if(side!=='inside'&&rim.arcs.length>=2){
          const end=rim.arcs.at(-1).to;
          if(Math.hypot(end[0]-rim.from[0],end[1]-rim.from[1])>3)
            rim.arcs.push({to:rim.from,bend:-1});
        }
        const [l,t,d,e]=bounds(points(o));
        o.center=[l+d/2,t+e/2];
        // Fit in a robust box without stretching the donor or allowing
        // very thin hosts to collapse the added layers.
        const W=Math.max(w,.55*h),H=Math.max(h,.55*w);
        const radius=Math.min(a*W/d,b*H/e);
        o.scale=Math.max(.28,Math.min(2.3,radius));
        o.xy=[x+u*w,y+v*h];
        if(mode==='contact')join(parent,o,side);
        if(mode==='loose'){
          const end=Math.max(...p.objects.flatMap(points).map(q=>q[0]));
          o.xy=[end+24+d*o.scale/2,0];
        }
        p.objects.push(o);
      }
    }
    const [l,t,d,e]=bounds(p.objects.flatMap(points)),zoom=748/Math.max(d,e,170);
    for(const o of p.objects){
      o.xy=[512+zoom*(o.xy[0]-l-d/2),512+zoom*(o.xy[1]-t-e/2)];
      o.scale*=zoom;
    }
    return p;
  }
  return {run,draw:base.draw,parse};
}
