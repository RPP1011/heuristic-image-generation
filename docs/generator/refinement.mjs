// Text-conditioned discrete search over the same editable poses that the
// image encoder writes. No image gradients, raster generation or diffusion model.
import table from "./relation-table.mjs";
import settings from "./setting-table.mjs";
import { visibility } from "../renderer.mjs";

const clamp=(x,a,b)=>Math.max(a,Math.min(x,b));
const round=x=>+x.toFixed(3);
const square=x=>x*x;
const mean=(a,b)=>(a+b)/2;
const sub=(a,b)=>a.map((v,i)=>v-b[i]);
const relations={left:"left",right:"right",above:"above",over:"above",below:"below",under:"below",
  beneath:"below",beside:"beside",next:"beside",behind:"behind",front:"front",on:"on",atop:"on"};
export const sizeWords={small:-.45,tiny:-.8,large:.45,big:.45,huge:.8};

// Exact featureization of relations.rules. The first component is unsigned.
export function predictRelation(a,b,bridge) {
  const features=["prior","first "+a,"second "+b,...Array.from(new Set(bridge.split(" ")),w=>"token "+w)];
  if(!bridge || bridge.includes(" ")) features.push("phrase "+bridge);
  const keys=features.filter(k=>Object.hasOwn(table.weights,k));
  const scores=table.centers.map((_,i)=>keys.reduce((s,k)=>s+table.weights[k][i],0)/table.scale);
  const peak=Math.max(...scores), weights=scores.map(v=>Math.exp(v-peak)), sum=weights.reduce((a,b)=>a+b);
  return {keys,mean:[0,1,2].map(j=>table.centers.reduce((s,c,i)=>s+c[j]*weights[i],0)/sum)};
}

export function settingFor(tokens,used,seed,fill) {
  const i=tokens.findIndex((w,i)=>!used.has(i) && Object.hasOwn(settings,w) && (w!=="living" || tokens[i+1]==="room"));
  if(i<0) return null;
  const name=tokens[i], {sets,count,tones}=settings[name];
  used.add(i);
  if(name==="living") used.add(i+1);
  const auto=fill && sets.length ? sets[Math.abs(Math.trunc(seed))%sets.length] : [];
  const [high,center,low,floor]=tones;
  const environment={base:center.slice(),down:sub(low,high).map(x=>2*x),
    lights:[[66,56,58,96,30,29,23],[232,102,48,100,-23,-21,-17]],
    regions:[{box:[-1,158,257,257],base:floor.map((v,j)=>Math.round(mean(v,low[j]))),down:sub(floor,low)}]};
  return {name,count,auto,environment};
}

function parseEdges(tokens,used,rows,mentions) {
  const edges=[];
  let list=[];
  for(let k=0;k<mentions.length-1;k++) {
    const current=mentions[k], next=mentions[k+1];
    const ids=Array.from({length:next.start-current.end},(_,i)=>current.end+i);
    const span=ids.filter(i=>!used.has(i) && !["the","a","an"].includes(tokens[i]));
    const bridge=span.map(i=>tokens[i]).join(" ");
    // "on the left of" and "in front of" bind as directions.
    const idx=span.find(i=>!["facing","looking"].includes(tokens[i-1]) && Object.hasOwn(relations,tokens[i]) && tokens[i]!=="on") ??
      span.find(i=>tokens[i]==="on");
    const kind=idx===undefined?"near":relations[tokens[idx]];
    if(idx!==undefined) {
      used.add(idx);
      for(const j of span) if(["in","of","to","on"].includes(tokens[j])) used.add(j);
    }
    const left=kind==="on"?[...list,...current.rows]:current.rows;
    list=kind==="near" && bridge==="and"?[...list,...current.rows]:[];
    for(const a of left) for(const b of next.rows) {
      const first=rows[a].concept.replaceAll("_"," "),second=rows[b].concept.replaceAll("_"," ");
      const prior=predictRelation(first,second,bridge);
      const change=mentions.find(m=>m.rows.includes(a)).scale-next.scale;
      let ratio=clamp(prior.mean[2]*.76,-1.15,1.15);
      if(change) ratio=change+ratio*.2;
      if(kind==="on") ratio=Math.min(ratio,Math.log(.84/left.length));
      edges.push({a,b,kind,bridge,keys:prior.keys,prior:prior.mean.map(round),ratio:round(ratio),
        slot:left.indexOf(a),slots:left.length});
    }
  }
  return edges;
}

function orient(rows,mentions,data,tokens,used) {
  for(let k=0;k<mentions.length;k++) {
    const m=mentions[k],end=mentions[k+1]?.start??tokens.length;
    const text=tokens.slice(m.end,end);
    const facing=text.findIndex(w=>w==="facing"||w==="looking");
    for(const [j,id] of m.rows.entries()) {
      const row=rows[id], def=data.concepts[row.concept].variants[row.variant];
      const part=Object.keys(def.parts??{}).find(k=>k==="head" || k.endsWith("_head"));
      if(!part) continue;
      const dx=def.parts[part].center[0]-def.center[0];
      const dir=facing>=0?text[facing+1]:null;
      let right=dir==="right"?true:dir==="left"?false:null;
      if(m.rows.length===2 && right===null && (dir==="each" || text.includes("on"))) right=j===0;
      if(right!==null && Math.abs(dx)>.04*def.span) {
        row.mirror=right!==(dx>0);
        if(facing>=0) {
          used.add(m.end+facing); used.add(m.end+facing+1);
          if(dir==="each" && text[facing+2]==="other") used.add(m.end+facing+2);
        }
      }
      if(dir==="up" || dir==="down") {
        row.joints={[part]:{turn_deg:(dir==="up"?15:-15)*(dx>=0?1:-1)}};
        used.add(m.end+facing); used.add(m.end+facing+1);
      }
    }
  }
}

function profile(scene) {
  const {ids}=visibility(scene,64);
  const top=new Float32Array(128).fill(Infinity), base=new Float32Array(128).fill(-Infinity);
  let x0=1,x1=-1,y0=1,y1=-1;
  for(let i=0;i<ids.length;i++) if(ids[i]>1) {
    const x=i%128,y=Math.floor(i/128);
    const u=(x-63.5)/115,v=(y-63.5)/115;
    x0=Math.min(x0,u); x1=Math.max(x1,u); y0=Math.min(y0,v); y1=Math.max(y1,v);
    top[x]=Math.min(top[x],v); base[x]=Math.max(base[x],v);
  }
  return {x0,x1,y0,y1,top,base};
}

const bounds=(p,s)=>[p[0]+p[2]*s.x0,p[1]+p[2]*s.y0,p[0]+p[2]*s.x1,p[1]+p[2]*s.y1];
function frame(poses,shapes,grounded) {
  const boxes=poses.map((p,i)=>bounds(p,shapes[i]));
  const [x,y,r,b]=[0,1,2,3].map(k=>(k<2?Math.min:Math.max)(...boxes.map(v=>v[k])));
  const zoom=Math.min(232/Math.max(r-x,b-y),232/Math.max(...poses.map(p=>p[2])));
  const center=grounded ? Math.max(12+zoom*(b-y),184)-zoom*(b-y)/2 : 128;
  return poses.map(([u,v,s])=>[128+zoom*(u-mean(x,r)),center+zoom*(v-mean(y,b)),s*zoom]);
}

function contact(p,q,s,t) {
  const offsets=[];
  for(let i=0;i<128;i++) if(Number.isFinite(s.base[i])) {
    const x=p[0]+p[2]*(i-63.5)/115;
    const j=Math.round((x-q[0])/q[2]*115+63.5);
    if(Number.isFinite(t.top[j])) offsets.push(q[1]+q[2]*t.top[j]-p[2]*s.base[i]);
  }
  if(!offsets.length) return null;
  offsets.sort((a,b)=>a-b);
  return offsets[Math.floor(.18*offsets.length)]+1.5;
}

function cost(poses,shapes,edges,groups,grounded) {
  const boxes=poses.map((p,i)=>bounds(p,shapes[i]));
  let loss=0;
  for(let i=0;i<poses.length;i++) {
    const w=poses[i][2], [l,t,r,b]=boxes[i];
    if(grounded) loss+=square(Math.max(0,170-b)/14);
    loss+=.015*[6-l,6-t,r-250,b-250,24-w].reduce((v,x)=>v+square(Math.max(0,x)),0);
    for(let j=i+1;j<poses.length;j++){
      const [a,c,d,f]=boxes[j];
      const common=Math.max(0,Math.min(r,d)-Math.max(l,a))*Math.max(0,Math.min(b,f)-Math.max(t,c));
      const overlap=common/Math.max(1,Math.min((r-l)*(b-t),(d-a)*(f-c)));
      const e=edges.find(e=>e.a===i && e.b===j);
      const depth=e?.kind==="behind" || e?.kind==="front";
      loss+=depth?14*square(overlap-.26):e?.kind==="on"?3*square(Math.max(0,overlap-.36)):12*square(overlap);
    }
  }
  for(const m of groups) for(const i of m.rows.slice(1))
    loss+=6*square(Math.log(poses[i][2]/poses[m.rows[0]][2]));
  for(const {a,b,kind,prior,ratio,slot,slots} of edges) {
    const p=poses[a],q=poses[b], s=mean(p[2],q[2]),dx=(p[0]-q[0])/s,dy=(p[1]-q[1])/s;
    const [l,t,r,v]=boxes[a],[u,f,g,h]=boxes[b];
    loss+=1.5*square(Math.log(p[2]/q[2])-ratio);
    if(kind==="on") {
      const y=contact(p,q,shapes[a],shapes[b]);
      const target=(slot+.5)/slots-.5;
      loss+=(y===null?10:.022*square(y-p[1]))+6*square((p[0]-q[0])/q[2]-target);
    } else if(["above","below"].includes(kind)) {
      loss+=4*square(dx)+6*square((kind==="above"?f-v:t-h)/s-.09);
    } else if(["left","right","beside"].includes(kind)) {
      loss+=4*square(dy)+6*square((kind==="right"?l-g:u-r)/s-.09);
    } else {
      loss+=square(Math.abs(dx)-prior[0])+1.5*square(dy-prior[1]);
      if(kind==="near") loss+=.45*square(Math.max(0,.65+dx));
    }
  }
  return loss;
}

function depthOrder(rows,edges) {
  const pending=rows.map((_,i)=>i),order=[];
  const pairs=edges.flatMap(e=>e.kind==="behind"?[[e.a,e.b]]:["front","on"].includes(e.kind)?[[e.b,e.a]]:[]);
  while(pending.length) {
    const i=pending.findIndex(b=>!pairs.some(([u,v])=>b===v && pending.includes(u)));
    if(i<0) throw Error("Conflicting depth order");
    order.push(...pending.splice(i,1));
  }
  return order;
}

export function refine(latent,mentions,tokens,used,data,expand,mode,grounded=false) {
  const rows=latent.instances,edges=parseEdges(tokens,used,rows,mentions);
  orient(rows,mentions,data,tokens,used);
  const order=depthOrder(rows,edges);
  const steps=[];
  if(!edges.length) {
    if(mentions[0].scale) for(const row of rows) row.size=round(Math.min(232,row.size*Math.exp(mentions[0].scale)));
    return {edges,steps,order};
  }
  const cache=new Map();
  const shapes=rows.map(row=>{
    const key=JSON.stringify({...row,position:null,size:null});
    if(!cache.has(key)) cache.set(key,profile(expand({...latent,instances:[{...row,position:[128,128],size:230}]})));
    return cache.get(key);
  });
  let poses=rows.map(r=>[...r.position,r.size]);
  const score=ps=>cost(ps,shapes,edges,mentions,grounded);
  const record=(stage,accepted=0)=>steps.push({stage,accepted,loss:round(score(poses)),poses:poses.map(p=>p.map(round))});
  record("grid");
  // Chain a single proposal from the posterior means in mention order.
  for(const e of edges) {
    const {a,b,kind,ratio,prior}=e,p=poses[a],q=poses[b];
    q[2]=p[2]/Math.exp(ratio);
    const s=mean(p[2],q[2]);
    q[0]=p[0]+prior[0]*s; q[1]=p[1]-prior[1]*s;
    if(["above","below"].includes(kind)) {
      q[0]=p[0]; q[1]=p[1]+(kind==="above"?1:-1)*s;
    } else if(["left","right","beside"].includes(kind)) {
      q[0]=p[0]+(kind==="right"?-1:1)*s; q[1]=p[1];
    }
    if(kind==="on"){
      q[0]=128;
      p[0]=q[0]+q[2]*((e.slot+.5)/e.slots-.5);
      p[1]=contact(p,q,shapes[a],shapes[b])??(q[1]-s);
    }
  }
  poses=frame(poses,shapes,grounded);
  record("proposal");
  // Preserve the learned separation on unconstrained pairs when the
  // nearer object leaves at least half the other silhouette visible.
  let search=mode==="iterative";
  let visibleFraction;
  if(mode==="adaptive") {
    search=grounded || rows.length>2 || edges[0].kind!=="near";
    if(!search) {
      const placed=poses.map(([x,y,size],i)=>({...rows[i],position:[x,y],size}));
      const back=expand({...latent,instances:placed.slice(0,1)});
      const both=expand({...latent,instances:placed});
      const limit=Object.keys(back.surfaces).length;
      const count=p=>visibility(p,64).ids.reduce((n,k)=>n+(k>1 && k<=limit),0);
      visibleFraction=round(count(both)/Math.max(1,count(back)));
      search=visibleFraction<.5;
    }
  }
  if(search) {
    // These moves update the whole scene score. Recenter and re-evaluate
    // contacts after each move, including an edit to the support itself.
    let best=score(poses);
    for(const step of [32,16,8,4,2,1]) {
      let accepted=0;
      for(let pass=0;pass<2;pass++) {
        for(let i=0;i<rows.length;i++) for(const axis of [0,1,2]) {
          let winner=poses;
          for(const sign of [-1,1]) {
            const candidate=poses.map(p=>p.slice());
            candidate[i][axis]+=sign*step;
            if(candidate[i][2]<12) continue;
            for(const {a,b,kind} of edges.slice().reverse()) if(kind==="on") {
              const y=contact(candidate[a],candidate[b],shapes[a],shapes[b]);
              if(y!==null) candidate[a][1]=y;
            }
            const next=frame(candidate,shapes,grounded),loss=score(next);
            if(loss<best-1e-8) {winner=next;best=loss;}
          }
          if(winner!==poses) {poses=winner;accepted++;}
        }
      }
      record("step "+step,accepted);
    }
  }
  for(const [i,[x,y,size]] of poses.entries()) Object.assign(rows[i],{position:[round(x),round(y)],size:round(size)});
  if(grounded) shapes.forEach(({x0,x1,y1},i)=>{
    // A compact local footprint follows later edits of the instance.
    rows[i].footprint=[mean(x0,x1),y1,x1-x0].map(round);
  });
  latent.instances=order.map(i=>rows[i]);
  return {edges,steps,order,search,visibleFraction};
}
