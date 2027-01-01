import { viewCompiler } from "./views.mjs";
import { partition } from "./faces.mjs";
import { checkRole } from "./entities.mjs";
// The background and each inferred region are ordinary, editable world-space
// surfaces. Parent transforms also move any details inferred inside the region.
const triple = a=>Array.isArray(a) && a.length===3 && a.every(Number.isFinite);
const finite = a=>Array.isArray(a) && a.every(Number.isFinite);
function material({base,across=[0,0,0],down=[0,0,0],lights=[],grain}) {
  if (![base,across,down].every(triple) || !Array.isArray(lights)) throw Error("Invalid environment tone");
  const tone=structuredClone({base,across,down}), light={};
  lights.forEach((v,i)=>{
    if (!finite(v) || v.length!==7 || v[2]<=0 || v[3]<=0) throw Error("Invalid environment light");
    light["spot"+i]=v.slice(0,4);
    tone["spot"+i]=v.slice(4);
  });
  if (grain && (!finite(grain) || grain.length!==5 || grain[1]<=0 || grain[3]<=0))
    throw Error("Invalid environment grain");
  return {tone,tilt:true,light,...(grain?{grain:grain.slice()}:{})};
}

export function installEnvironment(scene,env,instances) {
  if (!env) return;
  Object.assign(scene.surfaces.background,material(env));
  if (!Array.isArray(env.regions??[])) throw Error("Invalid regions");
  (env.regions??[]).forEach(({parent,outline,box,rim,shift=[0,0],...tone},i)=>{
    if (box!==undefined) {
      if (!finite(box) || box.length!==4 || box[0]>=box[2] || box[1]>=box[3] || outline!==undefined)
        throw Error("Invalid region box");
      const [x,y,r,b]=box;
      outline=[x,y,r,y,r,b,x,b];
    }
    if (!finite(outline) || outline.length<6 || outline.length%2 || !finite(shift) || shift.length!==2)
      throw Error("Invalid region geometry");
    if (parent!=null && !(Number.isInteger(parent) && parent>=0 && parent<i))
      throw Error("Invalid region parent");
    const name="environment."+i;
    scene.groups[name]={parent:parent==null?"world":"environment."+parent,pivot:[0,0],shift:shift.slice()};
    if (rim!==undefined) {
      if (!box || !finite(rim) || rim.length!==4 || rim[0]<=0) throw Error("Invalid panel rim");
      const [x,y,r,b]=box, w=rim[0];
      scene.surfaces[name+".rim"]={parent:name,depth:++scene.count,
        outline:[x-w,y-w,r+w,y-w,r+w,b+w,x-w,b+w],tilt:false,tone:{base:rim.slice(1)}};
    }
    scene.surfaces[name]={parent:name,depth:++scene.count,outline:outline.slice(),...material(tone)};
  });
  const floor=scene.surfaces["environment.0"];
  if(floor) instances.forEach(({footprint,position=[128,128],size=192},i)=>{
    if(footprint===undefined) return;
    if(!triple(footprint) || footprint[2]<=0) throw Error("Invalid footprint");
    const [x,y,width]=footprint;
    const key="shade"+i, span=size*width;
    floor.light[key]=[position[0]+size*x+span*.04,position[1]+size*y,span*.35,span*.05];
    floor.tone[key]=floor.tone.base.map(c=>-Math.round(c*.55));
  });
}

// A separate, closed grammar for the geometry-only experiment. The neutral
// palette and border dimensions live in the decoder and are shared by all views.
export function structuralEnvironment(latent,bindings) {
  const check=ok=>{if(!ok) throw Error("Invalid structural latent");};
  const fields=(o,keys)=>check(o && !Array.isArray(o) && typeof o==="object" && Object.keys(o).every(k=>keys.includes(k)));
  const quant=(n,min=0,max=256)=>Number.isInteger(n) && n>=min && n<=max && n%4===0;
  const pair=(p,lo,hi)=>Array.isArray(p) && p.length===2 && p.every(x=>quant(x,lo,hi));
  fields(latent,["structure","instances","vocabulary"]);
  check(latent.instances.length<=16);
  for(const row of latent.instances) {
    fields(row,["concept","variant","position","size","mirror","part","joints","turn_deg"]);
    const angle=v=>Number.isInteger(v) && Math.abs(v)<=180;
    if(row.turn_deg!==undefined) check(angle(row.turn_deg));
    if(row.joints!==undefined) {
      check(row.joints && typeof row.joints==="object" && !Array.isArray(row.joints) && Object.keys(row.joints).length<=8);
      for(const change of Object.values(row.joints)) {
        fields(change,["turn_deg","shift","mirror"]);
        if(change.turn_deg!==undefined) check(angle(change.turn_deg));
        if(change.shift!==undefined) check(pair(change.shift,-256,256));
      }
    }
    check(typeof row.concept==="string" && (row.variant===undefined || typeof row.variant==="string") &&
      (row.part===undefined || typeof row.part==="string") && pair(row.position,-256,512) && quant(row.size,4,768));
  }
  const s=latent.structure;
  fields(s,["split","splitRole","panels","repeats","view","cuts","faces","pieces","views"]);
  check(s.splitRole===undefined || s.split!==undefined);
  checkRole("split",s.splitRole);
  const {split,panels=[],repeats=[]}=s;
  check(Array.isArray(panels) && panels.length<=4 && Array.isArray(repeats) && repeats.length<=2);
  const regions=[];
  // Record the exact groups emitted here, including every member of a repeat.
  const bind=(kind,index,n=1)=>bindings?.push({kind,index,
    roots:Array.from({length:n},(_,i)=>"environment."+(regions.length+i))});
  if(s.faces!==undefined || s.cuts!==undefined || s.view!==undefined) {
    partition(s,(index,region)=>{
      bind("face",index);
      regions.push(region);
    });
  }
  if(split!==undefined) {
    check(quant(split,4,252));
    bind("split",0);
    // Keep the observed horizon visible even when faces fill both sides.
    regions.push(s.faces ? {box:[-1,split-1,257,split+1],base:[95,101,105]} :
      {box:[-1,split,257,257],base:[157,151,138],down:[-24,-24,-24]});
  }
  for(const [index,line] of repeats.entries()) {
    fields(line,["axis","origin","count","length","spacing","role"]);
    checkRole("repeat",line.role);
    const {axis,origin,count,length,spacing}=line;
    check(["vertical","horizontal"].includes(axis) && pair(origin,0,256) && quant(length,4,256) &&
      quant(spacing,4,96) && Number.isInteger(count) && count>1 && count<=8);
    bind("repeat",index,count);
    const vertical=axis==="vertical";
    for(let i=0;i<count;i++) {
      const x=origin[0]+(vertical?i*spacing:0),y=origin[1]+(vertical?0:i*spacing);
      regions.push({box:[x,y,x+(vertical?3:length),y+(vertical?length:3)],base:[95,101,105]});
    }
  }
  for(const [index,panel] of panels.entries()) {
    fields(panel,["position","size","role"]);
    checkRole("panel",panel.role);
    bind("panel",index);
    check(pair(panel.position,0,256) && pair(panel.size,4,256));
    const [x,y]=panel.position,[w,h]=panel.size.map(v=>v/2);
    regions.push({box:[x-w,y-h,x+w,y+h],rim:[3,64,72,81],base:[190,209,215]});
  }
  if(s.pieces!==undefined || s.views!==undefined) {
    // Corners carry perspective. Parent indices refer to earlier pieces,
    // never absolute renderer indices, even when diagnostics are present.
    const roots=[];
    const forms={panel:[168,198,211],frame:[53,69,80],slab:[169,157,133],
      detail:[87,105,118],inset:[217,225,229],support:[104,102,98],
      paper:[248,249,246],blue:[44,103,175],gold:[236,185,64],green:[78,121,89],
      plaster:[201,198,190],clay:[179,179,171],carpet:[150,123,89],fabric:[246,221,157],
      leather:[98,60,40],hide:[145,97,61],wood:[155,88,47],skin:[183,117,78],metal:[200,196,179],
      oxblood:[100,45,44],navy:[28,40,60],pine:[33,66,49],moss:[60,93,48],bark:[67,44,31]};
    const views=viewCompiler(s.views,forms,regions,bindings);
    check(Array.isArray(s.pieces)&&s.pieces.length<=96);
    for(const [index,piece] of s.pieces.entries()) {
      fields(piece,["outline","role","form","parent","shift","view","offsets"]);
      const {outline,form,parent,shift=[0,0]}=piece;
      checkRole("piece",piece.role);
      check(typeof form==="string" && Object.hasOwn(forms,form));
      check(Array.isArray(outline)&&outline.length>=6&&outline.length<=24&&
        outline.length%2===0&&outline.every(v=>Number.isInteger(v)&&v>=0&&v<=256));
      check(parent===undefined || (Number.isInteger(parent)&&parent>=0&&parent<index));
      check(pair(shift,-256,256));
      bind("piece",index);
      roots.push(regions.length);
      regions.push({outline,shift,base:forms[form],parent:parent===undefined?undefined:roots[parent]});
      views.attach(piece,index,roots[index]);
    }
    views.finish();
  }
  return {base:[226,222,211],regions};
}
