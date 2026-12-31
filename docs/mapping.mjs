// Expose the exact group and surface records behind each supported subject.
// The plan describes the original prompt. Selected geometry comes from the
// current scene, including any edits applied since generation.
export function subjects(spec, scene) {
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
    row("Vase",/^vase$/,["vase","vase_color","side"]);
    row("Flowers",/^flower_\d+$/,["flowers","flower_color"]);
    row("Coffee",/^mug_\d+$/,["mugs","mug_color","side"]);
    row("Apples",/^apple_\d+$/,["apples","apple_color","side"]);
  } else if (kind==="space") {
    row("Rocket",/^rocket$/,["rocket","color","side"]);
    row("Planet",/^planet$/,["planet","planet_color"]);
    row("Moons",/^moon_\d+$/,["count","moon_color"]);
  } else if (kind==="alpine") {
    row("Train",/^train$/,["kind","color","side"]);
    asset("Carriages",/^carriage_\d+$/);
  } else if (kind==="desert") asset("Balloons",/^balloon_\d+$/);
  else if (kind==="reef") asset("Fish",/^fish_\d+$/);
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
  return {
    groups:filter(scene.groups,([key])=>members.has(key)),
    surfaces:filter(scene.surfaces,([,s])=>members.has(s.parent)),
  };
}
