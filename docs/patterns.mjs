// Pattern definitions have no reference to the object, input modality or
// output resolution. Closest binding wins. Explicit null clears inheritance.
export function patternFor(scene, surface, step) {
  const {groups, patterns} = scene;
  let name = surface.parent, binding = surface.pattern;
  while (binding === undefined && name != null) {
    binding = groups[name].pattern;
    if (binding === undefined) name = groups[name].parent;
  }
  if (binding == null) return null;
  const id = typeof binding === "string" ? binding : binding.use;
  if (typeof id !== "string" || !patterns || !Object.hasOwn(patterns, id))
    throw Error("Unknown pattern " + id);
  const def = patterns[id];
  if (def?.type !== "stripes") throw Error("Expected a stripes pattern");
  const pose = typeof binding === "string" ? {} : binding;
  if (Object.keys(pose).some(k => !["use","angle","pitch","phase","bend"].includes(k)))
    throw Error("Unknown pattern binding field");
  const {color, duty = .5, angle = 0, pitch, phase = 0, bend = 0} = {...def, ...pose};
  if (![pitch,duty,angle,phase,bend].every(Number.isFinite) || pitch <= 0 ||
      !(duty > 0 && duty < 1) || !Array.isArray(color) || color.length !== 3 ||
      !color.every(x => Number.isFinite(x) && x >= 0 && x <= 255))
    throw Error("Invalid stripes pattern");
  const [x,y] = groups[name].pivot;
  const a = angle * (Math.PI / 180);
  return {x,y,color,duty,phase,bend, c:Math.cos(a)/pitch, s:Math.sin(a)/pitch,
          span:step/pitch};
}

// Integral of a periodic unit pulse. Averaging over a subsample footprint
// keeps very narrow bands from aliasing into wide false stripes.
function integral(t, duty) {
  const n = Math.floor(t);
  return n*duty + Math.min(t-n,duty);
}

export function stripeCoverage(p, x, y) {
  if (p.span > 1024) return p.duty;
  x -= p.x;
  y -= p.y;
  let t = x*p.s + y*p.c + p.phase + p.duty/2;
  if (p.bend) t += p.bend * Math.sin((x*p.c-y*p.s)*Math.PI/2);
  if (p.span < 1e-7) return +(t-Math.floor(t) < p.duty);
  return Math.max(0,Math.min(1,
    (integral(t+p.span/2,p.duty)-integral(t-p.span/2,p.duty))/p.span));
}
