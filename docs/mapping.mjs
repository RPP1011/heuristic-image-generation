import { rootName, entityRows } from "./generator/entities.mjs";
import { structuralEnvironment } from "./generator/environment.mjs";

// Expose the exact group and surface records behind each supported subject.
// The plan describes the original prompt. Selected geometry comes from the
// current scene, including any edits applied since generation.
export function subjects(spec, scene) {
  if (spec.source==="vocabulary") {
    const bindings=[];
    if(spec.latent.structure) structuralEnvironment(spec.latent,bindings);
    return entityRows(spec.latent,bindings).map((entity,i)=>{
      const {name,id,kind,roots,path}=entity;
      const value=path.reduce((node,key)=>node[key],spec.latent);
      return kind==="instance" ?
        {label:rootName(value,i).replaceAll("_"," "),roots,explicit:value,defaults:{}} :
        {label:name+" ("+id+")",roots,explicit:{...entity,value},defaults:{}};
    });
  }
  const {kind,landmark}=spec.resolved;
  const list=[];
  function row(label, pattern, keys) {
    const roots=Object.keys(scene.groups).filter(name=>pattern.test(name));
    if (!roots.length) return;
    const values = source => Object.fromEntries(keys.filter(k=>k in source).map(k=>[k,source[k]]));
    list.push({label,roots,explicit:values(spec.explicit),defaults:values(spec.defaults)});
  }
  const asset = (label,pattern) => row(label,pattern,["kind","count","color","side"]);
  if (!kind) {
    row(landmark==="cottage"?"Cottage":"Lighthouse",/^(?:lighthouse|cottage|lantern)$/,["landmark","landmark_color","landmark_side"]);
    row("Sailboats",/^boat_\d+$/,["boats","boats_plural","boats_color","boats_side"]);
    row("Gulls",/^gull_\d+$/,["gulls","gulls_plural","gulls_color","gulls_side"]);
  } else if (kind==="table") {
    row("Vase",/^vase$/,["vase","vase_color","vase_striped","side"]);
    row("Flowers",/^flower_\d+$/,["flowers","flower_color"]);
    row("Coffee",/^mug_\d+$/,["mugs","mug_color","mug_striped","side"]);
    row("Apples",/^apple_\d+$/,["apples","apple_color","apple_striped","side"]);
  } else if (kind==="space") {
    row("Rocket",/^rocket$/,["rocket","color","rocket_striped","side"]);
    row("Planet",/^planet$/,["planet","planet_color"]);
    row("Moons",/^moon_\d+$/,["count","moon_color"]);
  } else if (kind==="alpine") {
    row("Train",/^train$/,["kind","color","side"]);
    asset("Carriages",/^carriage_\d+$/);
  } else if (kind==="desert") asset("Balloons",/^balloon_\d+$/);
  else if (kind==="reef") row("Fish",/^fish_\d+$/,["kind","count","color","fish_striped","side"]);
  else if (kind==="city") asset("Towers",/^tower_\d+$/);
  row("Title",/^heading$/,["title"]);
  return list;
}

export function inspectSubject(scene, roots) {
  const members=new Set(roots);
  for (const name of Object.keys(scene.groups)) {
    let parent=scene.groups[name].parent;
    const seen=new Set();
    while (parent && !seen.has(parent)) {
      if (members.has(parent)) {members.add(name);break;}
      seen.add(parent);
      parent=scene.groups[parent]?.parent;
    }
  }
  const filter=(data,keep)=>Object.fromEntries(Object.entries(data).filter(keep));
  const groups=filter(scene.groups,([key])=>members.has(key));
  const surfaces=filter(scene.surfaces,([,s])=>members.has(s.parent));
  const ids=new Set([...Object.values(groups),...Object.values(surfaces)]
    .map(v=>typeof v.pattern==="string" ? v.pattern : v.pattern?.use).filter(Boolean));
  const result={groups,surfaces};
  if (ids.size) result.patterns=filter(scene.patterns ?? {},([key])=>ids.has(key));
  return result;
}
