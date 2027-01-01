// Both prompt plans and RGB observations refer to this same dictionary.
// Expanding a latent creates a single ordinary scene for the visibility pass.
import { unpack, recipe, decode, frame } from "./curves.mjs";
import { drawing } from "./sketch.mjs";
import { visibility } from "../renderer.mjs";
import { COLORS } from "./plan.mjs";
import { refine, sizeWords, settingFor } from "./refinement.mjs";
import { rootName, entityRows, resolveEntity, changeEntity } from "./entities.mjs";
import { installEnvironment, structuralEnvironment } from "./environment.mjs";

const own = (o,k) => Object.hasOwn(o,k);
const keys = Object.keys;
const pair = v => Array.isArray(v) && v.length===2 && v.every(Number.isFinite);
const rgb = v => Array.isArray(v) && v.length===3 && v.every(x=>Number.isFinite(x) && x>=0 && x<=255);
const words = s => s.toLowerCase().match(/[\p{L}\d]+/gu) || [];
const hex = s => s.match(/../g).map(x=>parseInt(x,16));
const paper = [245,243,234];
const colors = Object.fromEntries(Object.entries(COLORS).map(([k,v])=>[k,hex(v)]));
const counts = {one:1,two:2,three:3,four:4,five:5,six:6,seven:7,eight:8};
const ignore = new Set("a an the of with and in on to at next beside plus sketch sketches drawing drawings illustration picture photo showing draw subjects".split(" "));

function project(shape, [x,y,a,b,c,d]) {
  const pts=[];
  for(let i=0;i<shape.length;i+=2)
    pts.push(x+a*shape[i]+c*shape[i+1], y+b*shape[i]+d*shape[i+1]);
  return pts;
}

export {rootName};

function insert(scene, data, poses, row, index) {
  const {concept,position=[128,128],size=192,turn_deg=0,mirror=false,pose=[0,0],joints={},color,part}=row;
  if (!own(data.concepts,concept)) throw Error("Unknown concept "+concept);
  const variants=data.concepts[concept].variants;
  const variant=row.variant ?? keys(variants)[0];
  if (!own(variants,variant)) throw Error("Unknown variant "+variant+" for "+concept);
  if (!pair(position) || !Number.isFinite(size) || size<=0 || !Number.isFinite(turn_deg) ||
      typeof mirror!=="boolean" || (color!==undefined && !rgb(color))) throw Error("Invalid pose or color for "+concept);
  const def=variants[variant], root=rootName(row,index), ns=name=>name==="world"?root:root+"."+name;
  let {groups,surfaces,center,span,patterns={}}=def;
  if (variant==="motif") {
    // Every occurrence refers to the same learned cell. The palette is shared.
    const n=def.grid?2:3, m=def.grid?2:1;
    center=[8*n,8*m]; span=16*n;
    groups={}; surfaces={};
    for(let j=0;j<m;j++) for(let i=0;i<n;i++) {
      const parent="cell_"+i+"_"+j;
      groups[parent]={parent:"world",pivot:[8,8],shift:[16*i,16*j]};
      for(const [k,polygon] of def.unit.entries()) {
        surfaces[parent+"_"+k]={parent,depth:Object.keys(surfaces).length+1,
          outline:polygon.map(c=>c*16/15),tilt:false,tone:{base:[54,64,74]}};
      }
    }
  }
  if (variant==="sketch") {
    if (!pair(pose)) throw Error("Invalid sketch controls");
    const code=recipe(poses,def.word,...pose);
    const p=drawing(frame(decode(poses,code)),{ink:color??[31,44,48]});
    delete p.groups.world;
    delete p.groups.background;
    for(const k in p.surfaces) if(p.surfaces[k].parent==="background") delete p.surfaces[k];
    groups=p.groups; surfaces=p.surfaces; center=[127.5,127.5]; span=230;
  } else if (row.pose) throw Error("Pose coefficients require a sketch variant");
  if (part) {
    if (!own(def.parts??{},part)) throw Error("Unknown part "+part+" of "+concept);
    ({center,span}=def.parts[part]);
  }
  const included=g=>{
    if (!part) return true;
    while (g && g!=="world") {
      if (g===part) return true;
      g=groups[g].parent;
    }
    return false;
  };
  for(const k of keys(joints)) if (!own(groups,k) || !included(k)) throw Error("Unknown joint "+k);
  scene.groups[root]={parent:"world",pivot:center.slice(),shift:position.map((x,i)=>x-center[i]),
    scale:size/span,turn_deg,mirror};
  if (row.pattern) {
    if (!own(scene.patterns??{},row.pattern)) throw Error("Unknown pattern "+row.pattern);
    scene.groups[root].pattern=row.pattern;
  }
  function pattern(o) {
    if (!o.pattern) return;
    if (typeof o.pattern==="string") o.pattern=ns(o.pattern);
    else o.pattern.use=ns(o.pattern.use);
  }
  for (const [name,pattern] of Object.entries(patterns)) {
    (scene.patterns??={})[ns(name)]=structuredClone(pattern);
  }
  // Keep ancestors of selected subtrees for their local transforms.
  const ancestors=new Set();
  if (part) for(let k=part;k && k!=="world";k=groups[k].parent) ancestors.add(k);
  for(const [name,params] of Object.entries(groups)) {
    if (!included(name) && !ancestors.has(name)) continue;
    const g=structuredClone(params);
    g.parent=ns(g.parent??"world");
    pattern(g);
    if (own(joints,name)) {
      for(const [field,v] of Object.entries(joints[name])) {
        if (field==="shift"? !pair(v) : field==="mirror"? typeof v!=="boolean" :
            field==="scale"? !(Number.isFinite(v) && v>0) : field!=="turn_deg" || !Number.isFinite(v))
          throw Error("Invalid joint override "+field);
        g[field]=structuredClone(v);
      }
    }
    scene.groups[ns(name)]=g;
  }
  for(const [name,obj] of Object.entries(surfaces).sort((a,b)=>a[1].depth-b[1].depth)) {
    if (!included(obj.parent)) continue;
    const {shape,affine,...s}=structuredClone(obj);
    if (shape) s.outline=project(data.shapes[shape],affine);
    s.parent=ns(s.parent);
    if (s.shadow_from) s.shadow_from=ns(s.shadow_from);
    pattern(s);
    if (color && variant!=="sketch") {
      // Tint the midtones while retaining the original highlights, shadows and markings.
      const base=s.tone.base, l=base.reduce((a,b)=>a+b,0)/765;
      const f=Math.max(0,Math.min(.85,4*l*(1-l)));
      s.tone.base=base.map((x,k)=>Math.round(x*(1-f)+f*color[k]));
    }
    s.depth=++scene.count;
    scene.surfaces[root+"."+name]=s;
  }
}

function layout(instances,vertical) {
  const n=instances.length, cols=vertical?1:n<=3?n:Math.ceil(Math.sqrt(n)), rows=Math.ceil(n/cols);
  for(let i=0;i<n;i++) {
    const r=Math.floor(i/cols), count=Math.min(cols,n-r*cols);
    const x=(i%cols+.5)*256/count,y=(r+.5)*256/rows;
    Object.assign(instances[i],{position:[+x.toFixed(3),+y.toFixed(3)],size:Math.floor(215/Math.max(cols,rows))});
  }
}

export function vocabulary(data) {
  if (data.format!=="shared-v1") throw Error("Expected shared-v1 vocabulary");
  const poses=unpack(Uint8Array.from(atob(data.curves),x=>x.charCodeAt(0)));
  const lexicon=new Map();
  let maxWords=1;
  for(const [concept,{aliases}] of Object.entries(data.concepts)) for(const phrase of aliases) {
    const tokens=words(phrase), label=tokens.join(" ");
    if (lexicon.has(label) && lexicon.get(label)!==concept) throw Error("Ambiguous subject "+label);
    lexicon.set(label,concept);
    maxWords=Math.max(maxWords,tokens.length);
  }
  function expand(latent,bindings) {
    if (latent.vocabulary!==data.version) throw Error("Different vocabulary revision. Load "+latent.vocabulary);
    if (!Array.isArray(latent.instances)) throw Error("Missing instances");
    const background=latent.background??paper;
    if (!rgb(background)) throw Error("Invalid background");
    const scene={units:"px at 256 square",groups:{world:{pivot:[128,128]}},count:1,
      surfaces:{background:{parent:"world",depth:1,outline:[-1,-1,257,-1,257,257,-1,257],tilt:false,tone:{base:background.slice()}}}};
    const env=own(latent,"structure")?structuralEnvironment(latent,bindings):latent.environment;
    installEnvironment(scene,env,latent.instances);
    if (latent.patterns) scene.patterns=structuredClone(latent.patterns);
    latent.instances.forEach((row,i)=>insert(scene,data,poses,row,i));
    delete scene.count;
    return scene;
  }
  // Estimate contact in scene units from geometry alone. The renderer still
  // evaluates RGB once, after every instance has a position and depth.
  function settle(latent) {
    const [support,...occupants]=latent.instances;
    function boundary(row,top) {
      const {ids}=visibility(expand({...latent,instances:[row]}),128);
      const result=new Array(256).fill(null);
      for(let i=0;i<ids.length;i++) if(ids[i]>1 && (!top || result[i%256]===null))
        result[i%256]=Math.floor(i/256);
      return result;
    }
    const target=boundary(support,true);
    for(const row of occupants) {
      const base=boundary(row,false), offsets=[];
      for(let x=0;x<256;x++)
        if (base[x]!==null && target[x]!==null) offsets.push(target[x]-base[x]);
      if (!offsets.length) continue;
      offsets.sort((a,b)=>a-b);
      row.position[1]=+(row.position[1]+offsets[Math.floor(.2*offsets.length)]+2).toFixed(3);
    }
  }
  function plan(prompt, seed=2, mode="adaptive") {
    if(!["baseline","single","iterative","adaptive"].includes(mode)) throw Error("Invalid planner mode");
    const mentions=[];
    const tokens=words(prompt), used=new Set(), instances=[], hits=[];
    const sketch=tokens.some(w=>w==="sketch" || w==="sketches");
    let background=paper.slice();
    const startsAt=i=>Array.from({length:maxWords},(_,n)=>tokens.slice(i,i+n+1).join(" ")).some(x=>lexicon.has(x));
    const anchors=[];
    // Skip a color adjective that is also a noun, e.g. "orange bicycle".
    const modifier=i=>own(colors,tokens[i]) && (tokens[i+1]==="background" || startsAt(i+1) ||
      (tokens[i+1]==="striped" && startsAt(i+2)));

    for(let i=0;i<tokens.length;i++) {
      if(tokens[i]==="background" && own(colors,tokens[i-1])) {
        used.add(i-1); used.add(i); background=colors[tokens[i-1]].slice(); continue;
      }
      for(let n=Math.min(tokens.length-i,maxWords);n>=1;n--) {
        const alias=tokens.slice(i,i+n).join(" "), concept=lexicon.get(alias);
        if (!concept || (n===1 && modifier(i))) continue;
        if (alias==="portrait" && tokens[i+1]==="of" && tokens.slice(i+2).some((_,j)=>startsAt(i+2+j))) {
          used.add(i);
          continue;
        }
        let before=i-1;
        let color=null,striped=false,scale=0;
        while (before>=0 && !used.has(before)) {
          const w=tokens[before];
          if (w==="striped" && !striped) striped=true;
          else if (own(colors,w) && !color) color=colors[w];
          else if(mode!=="baseline" && own(sizeWords,w) && !scale) scale=sizeWords[w];
          else break;
          used.add(before--);
        }
        const number=tokens[before], count=own(counts,number)?counts[number]:/^\d+$/.test(number)?Number(number):1;
        if (own(counts,number) || /^\d+$/.test(number)) used.add(before);
        if (count<1 || instances.length+count>16) throw Error("Use between one and sixteen subjects");
        const variants=data.concepts[concept].variants;
        const variant=sketch && variants.sketch?"sketch":keys(variants)[0];
        hits.push({alias,concept,variant,count});
        mentions.push({start:i,end:i+n,scale,rows:Array.from({length:count},(_,j)=>instances.length+j)});
        for (let j=0;j<count;j++) {
          const row={concept,variant};
          if (color) row.color=color.slice();
          if (striped) row.pattern="stripes";
          instances.push(row);
          anchors.push(i);
        }
        for(let j=0;j<n;j++) used.add(i+j);
        i+=n-1;
        break;
      }
    }
    const setting=mode!=="baseline" && !tokens.includes("background") && settingFor(tokens,used,seed,!instances.length);
    for(const concept of setting?.auto??[]) {
      const variant=keys(data.concepts[concept].variants)[0];
      mentions.push({start:tokens.length,end:tokens.length,scale:0,rows:[instances.length]});
      instances.push({concept,variant});
    }
    if (!instances.length) throw Error("No subject in the shared vocabulary");
    const between=anchors.length?tokens.slice(anchors[0]+1,anchors.at(-1)):[];
    const relation=instances.length===2 ? between.find(w=>["left","right","above","below","under"].includes(w)):null;
    const on=instances.length>1 && anchors.at(-1)>anchors.at(-2) &&
      tokens.slice(anchors.at(-2)+1,anchors.at(-1)).includes("on") && !between.includes("left") && !between.includes("right");
    if (relation && mode==="baseline") used.add(tokens.indexOf(relation));
    layout(instances,["above","below","under"].includes(relation));
    if (["right","below","under"].includes(relation))
      [instances[0].position,instances[1].position]=[instances[1].position,instances[0].position];
    if (on && mode==="baseline") {
      // A support is behind its occupants in the same depth pass.
      const support=instances.pop();
      if (instances.length>3) throw Error("Use up to three subjects on a support");
      layout(instances,false);
      const size=Math.min(144,Math.floor(222/instances.length));
      for(const row of instances) {
        row.size=size;
        row.position[1]=168-size*.45;
        if (instances.length===2 && instances[0].concept===instances[1].concept)
          row.mirror=row===instances[0];
      }
      instances.unshift({...support,position:[128,177],size:234});
    }
    const latent={vocabulary:data.version,background,instances};
    if (instances.some(row=>row.pattern)) latent.patterns={
      stripes:{type:"stripes",color:[38,53,68],duty:.32,pitch:14,angle:32}
    };
    const defaults={};
    let refinement;
    if (mode==="baseline") {
      if(on) settle(latent);
    } else {
      refinement={mode,...refine(latent,mentions,tokens,used,data,expand,mode,!!setting?.auto?.length)};
      if (setting) {
        latent.environment=setting.environment;
        defaults.setting={name:setting.name,trainingFrames:setting.count,subjects:setting.auto};
      }
    }
    const link=refinement?.edges.find(e=>e.kind!=="near")?.kind;
    return {source:"vocabulary",prompt,seed,latent,refinement,explicit:{subjects:hits,relation:mode==="baseline"?(on?"on":relation??null):link??null},defaults,
      resolved:{kind:"subjects",style:"vocabulary"},unparsed:tokens.filter((x,i)=>!used.has(i)&&!ignore.has(x))};
  }
  function describe(latent) {
    const bindings=[];
    const scene=expand(latent,bindings);
    return {scene,entities:entityRows(latent,bindings,data.concepts)};
  }
  function edit(latent,selector,changes) {
    const row=resolveEntity(describe(latent).entities,selector);
    const next=changeEntity(latent,row,changes);
    expand(next); // Validate the same closed grammar used by replay.
    return next;
  }
  return {plan,expand,describe,edit,build:spec=>expand(spec.latent),contains:word=>lexicon.has(words(word).join(" "))};
}
