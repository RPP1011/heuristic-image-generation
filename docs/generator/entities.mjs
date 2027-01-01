import { objectRoles } from "./object_roles.mjs";

// Semantic annotations are optional. Only these role IDs may enter a structural
// code. Aliases live here once and never change the shapes or their materials.
export const roles = {
  content: Object.fromEntries(["page","toolbar","address_bar","navigation","sidebar","headline","paragraph",
    "thumbnail","picture","flower","petal","center","leaf","bird","wing","bill","branch","facet","window","button"]
    .map(id=>[id,[id.replaceAll("_"," ")]])),
  piece: {
    ...objectRoles,
    wall:["wall"],floor:["floor","carpet"],branch:["branch"],foliage:["leaf cluster","leaves"],canopy:["foliage","canopy"],
    planter:["planter","plant pot"],stand:["side desk"],box:["box"],cubby:["storage unit"],
    cubby_shelf:["storage shelf"],seat:["seat cushion"],chair_back:["chair back"],
    armrest:["armrest"],person:["person"],person_head:["head","person head"],
    chair_leg:["chair leg"],chair_slat:["chair slat"],leg:["leg"],
    clothing:["clothing"],sleeve:["sleeve"],forearm:["forearm","arm"],knee:["knee"],foot:["foot"],
    mouse_pad:["mouse pad"],watch:["wristwatch","watch","watch band","wristband"],
    wristband:["wristband","watch band","watch","wristwatch"],
    monitor:["monitor","desktop display"],monitor_screen:["monitor screen","display area"],
    display_stand:["display stand","monitor stand"],laptop:["laptop","notebook computer"],
    lid:["laptop lid","lid"],laptop_screen:["laptop screen","notebook display"],laptop_base:["laptop base","keyboard deck"],
    laptop_keyboard:["laptop keyboard","built in keyboard"],trackpad:["trackpad","touchpad"],
    picture_frame:["picture frame","wall art"],framed_print:["framed print","print"],
    mouse:["mouse","computer mouse"],keyboard:["external keyboard","keyboard"],
    desk:["desk","work surface"],desk_leg:["desk leg","table leg"],shelf:["shelf","riser"],
    remote:["remote control","remote"],window:["window","window opening"],
    curtain:["curtain","drape"],chair:["chair","armchair"],plant:["plant","foliage"],
    hand:["hand"],screen_detail:["screen detail","on-screen image"]
  },
  panel: {
    monitor_screen: ["monitor screen", "monitor", "computer display", "computer screen", "screen", "display"],
    tv_screen: ["television screen", "TV screen", "TV", "television", "screen", "display"],
    laptop_screen: ["laptop screen", "notebook display", "laptop display", "screen", "display"],
    screen_detail: ["screen detail", "display region", "on-screen image"],
    microwave_front: ["microwave front", "microwave", "microwave oven", "appliance front"],
    oven_door: ["oven door", "oven front", "oven window", "appliance door"],
    window_pane: ["window pane", "window glass", "pane", "window"],
    keycap: ["keycap", "keyboard key", "key"],
    button: ["button", "push button", "control button"],
    box_face: ["box face", "carton face", "package panel"],
    engine_intake: ["engine intake", "jet intake", "air inlet"],
    gap: ["gap", "negative space", "opening"],
  },
  repeat: {
    shelves: ["shelves", "shelf edges", "shelf boards", "shelving"],
    chair_slats: ["chair slats", "chair back slats", "backrest slats"],
    blind_slats: ["blind slats", "window blinds", "blinds", "louvers"],
    ripples: ["ripples", "water ripples", "reflection bands"],
  },
  split: {
    bed_edge: ["bed edge", "bedding boundary", "edge of bed"],
    counter_edge: ["counter edge", "countertop edge", "worktop edge"],
    desk_edge: ["desk edge", "desktop edge", "work surface edge"],
    floor_edge: ["floor boundary", "floor edge", "base line"],
    table_edge: ["table edge", "tabletop edge", "edge of table"],
    ground_edge: ["ground boundary", "ground edge", "ground line"],
  },
};

export function checkRole(kind,role) {
  if(role!==undefined && (typeof role!=="string" || !Object.hasOwn(roles[kind],role)))
    throw Error("Unknown "+kind+" role. Choose "+Object.keys(roles[kind]).join(", "));
}

export function rootName(row,index) { return row.concept+"_"+(index+1); }

const normalize=s=>s.toLowerCase().replace(/[-_\s]+/g," ").trim();
const unique=a=>[...new Set(a.map(normalize).filter(Boolean))];

// The slot ID survives moves. Position words are computed anew after every edit.
function directions(point,points) {
  if(!point || points.length<2) return [];
  const result=[];
  for(const [axis,low,middle,high] of [[0,"left","center","right"],[1,"upper","middle","lower"]]) {
    const values=points.map(p=>p[axis]).sort((a,b)=>a-b), x=point[axis];
    if(values.filter(v=>v===x).length!==1) continue;
    if(x===values[0]) result.push(low);
    else if(x===values.at(-1)) result.push(high);
    else if(!result.length && values.length%2 && x===values[Math.floor(values.length/2)]) result.push(middle);
  }
  return result;
}

export function entityRows(latent,bindings,concepts={}) {
  const rows=latent.instances.map((row,i)=>{
    const id=rootName(row,i);
    const subject=row.concept.replaceAll("_"," ");
    const words=row.part?[subject+" "+row.part.replaceAll("_"," "),row.part]:
      [subject,...(concepts[row.concept]?.aliases??[])];
    return {id,kind:"instance",path:["instances",i],roots:[id],source:"catalog",
      role:row.concept,point:row.position??[128,128],words};
  });
  for(const binding of bindings) {
    const {kind,index,roots}=binding;
    if(kind==="content") {
      const {role,slot,id,parent,path}=binding;
      rows.push({kind,index,roots,id,parent,path,role,slot,source:"embedded",
        words:role?roles.content[role]:["view element"]});
      continue;
    }
    const s=latent.structure;
    const item=kind==="split"?null:s[kind+"s"][index];
    if(kind==="piece") {
      const xy=[0,1].map(j=>item.outline.filter((v,i)=>i%2===j));
      const point=xy.map(v=>(Math.min(...v)+Math.max(...v))/2);
      for(let part=item;part;part=s.pieces[part.parent]) {
        for(let j=0;j<2;j++) point[j]+=part.shift?.[j]??0;
      }
      rows.push({id:"piece_"+(index+1),kind,roots,path:["structure","pieces",index],
        ...(item.parent===undefined?{}:{parent:"piece_"+(item.parent+1)}),
        source:item.role?"assigned":"geometry",role:item.role??null,point,
        words:item.role?roles.piece[item.role]:["framed panel","panel","frame"]});
      continue;
    }
    if(kind==="face") {
      rows.push({id:"face_"+(index+1),kind,roots,path:["structure","faces",index],
        source:"geometry",role:null,words:["surface "+(index+1),"cell "+item.cell,"surface","face"]});
      continue;
    }
    const role=kind==="split"?s.splitRole:item.role;
    const geometry=kind==="panel"?["panel","rectangle","rectangular panel"]:
      kind==="repeat"?[item.axis+" edges",item.axis+" lines","repeated edges","repeat"]:
      ["horizontal boundary","boundary","split"];
    rows.push({id:kind==="split"?"split":kind+"_"+(index+1),kind,roots,
      path:kind==="split"?["structure","split"]:["structure",kind+"s",index],
      source:role?"assigned":"geometry",role:role??null,point:item?.position??item?.origin,
      words:[...(role?roles[kind][role]:[]),...geometry]});
  }
  return rows.map(({point,words,...row})=>{
    const peers=rows.filter(r=>r.kind===row.kind && (!["instance","piece"].includes(row.kind) || r.role===row.role));
    const dir=directions(point,peers.map(r=>r.point));
    const alternatives=unique([...words,...dir.flatMap(w=>words.map(noun=>w+" "+noun))]);
    const name=[dir[0],words[0]].filter(Boolean).join(" ");
    return {...row,name,aliases:alternatives.filter(w=>w!==normalize(name))};
  });
}

export function resolveEntity(rows,selector) {
  if(typeof selector!=="string" || !normalize(selector)) throw Error("Expected an entity name");
  const key=normalize(selector);
  const byID=rows.find(r=>normalize(r.id)===key);
  if(byID) return byID;
  const hits=rows.filter(r=>normalize(r.name)===key || r.aliases.includes(key));
  if(!hits.length) throw Error("No entity named "+selector);
  if(hits.length>1) throw Error("Ambiguous name "+selector+". Choose "+hits.map(r=>r.id).join(", "));
  return hits[0];
}

export function changeEntity(latent,entity,{move,role,count}={}) {
  const next=structuredClone(latent);
  const {kind,path}=entity;
  const target=path.reduce((o,k)=>o[k],next);
  if(kind==="content") {
    if(role!==undefined || count!==undefined || !Array.isArray(move) || move.length!==2 || !move.every(Number.isInteger))
      throw Error("Embedded elements support local moves only");
    const host=next.structure.pieces[entity.index];
    const offsets=host.offsets??={};
    offsets[entity.slot]=(offsets[entity.slot]??[0,0]).map((v,i)=>v+move[i]);
    return next;
  }
  if(role!==undefined) {
    if(kind==="face") throw Error("Surface cells carry geometry only");
    if(kind==="instance") throw Error("Catalog subjects already have a concept");
    const dest=kind==="split"?next.structure:target;
    const field=kind==="split"?"splitRole":"role";
    if(role===null) delete dest[field];
    else { checkRole(kind,role); dest[field]=role; }
  }
  if(move!==undefined) {
    if(!Array.isArray(move) || move.length!==2 || !move.every(Number.isFinite)) throw Error("Expected a displacement");
    if(kind==="split") {
      if(move[0]!==0) throw Error("A horizontal boundary moves vertically");
      next.structure.split+=move[1];
    } else if(kind==="face" || kind==="piece") {
      target.shift=(target.shift??[0,0]).map((v,i)=>v+move[i]);
    } else {
      const field=kind==="repeat"?"origin":"position";
      target[field]=(target[field]??[128,128]).map((v,i)=>v+move[i]);
    }
  }
  if(count!==undefined) {
    if(kind!=="repeat") throw Error("Only a repeat has a count");
    target.count=count;
  }
  if(move===undefined && count===undefined && role===undefined) throw Error("No edit supplied");
  return next;
}
