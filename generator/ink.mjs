// A monochrome engraving. Each surface keeps its geometry, original lighting
// gradients and text bounds. Every hatch is attached to its owner's frame.
const paper = [249,238,211], nib = [23,32,40];
const luma = ([r,g,b]) => (r*0.29 + g*0.57 + b*0.14) / 255;

function identifier(name) {
  let h = 2166136261;
  for (const letter of name) h = Math.imul(h ^ letter.charCodeAt(0), 16777619);
  return h >>> 0;
}

export function ink(p) {
  // Estimate contrast at the title baseline from the backmost gradient.
  // A broad local light behind the heading keeps fine marks out of the type.
  const backdrop = Object.values(p.surfaces).reduce((a,b)=>a.depth<b.depth ? a : b);
  const ys = backdrop.outline.filter((v,i)=>i%2);
  const v = (33-Math.min(...ys))/Math.max(1,Math.max(...ys)-Math.min(...ys)) - 0.5;
  const reverse = luma(backdrop.tone.base) + v*luma(backdrop.tone.down ?? [0,0,0]) < 0.24;
  for (const [name, s] of Object.entries(p.surfaces)) {
    const seed = identifier(name);
    const border = s.parent === "paper";
    const heading = s.parent === "heading" || s.text;
    const background = /^(sky|space|lagoon|sea|river|window_light|valley|sand)$/.test(s.parent);
    const fading = background && !/^(river|sea|space)$/.test(s.parent);
    let l = Infinity, t = Infinity, r = -Infinity, b = -Infinity;
    for (let i=0; i<s.outline.length; i+=2) {
      const x=s.outline[i], y=s.outline[i+1];
      l=Math.min(l,x); r=Math.max(r,x);
      t=Math.min(t,y); b=Math.max(b,y);
    }
    const width = r-l, height = b-t;
    const size = Math.min(width,height);
    // Open the midtones but keep deep shadows for silhouette contrast.
    const lift = fading ? 0.34 : 0.16;
    for (const [key, rgb] of Object.entries(s.tone)) {
      const level = luma(rgb);
      if (key === "base") {
        const light = border ? 1 : heading ? (reverse ? 1 : 0)
          : Math.min(1,Math.max(0, (level-0.125)*1.22 + lift*Math.sin(level*Math.PI)));
        s.tone.base = paper.map((x,i)=>Math.round(nib[i]+(x-nib[i])*light));
      } else {
        s.tone[key] = paper.map((x,i)=>Math.round((x-nib[i])*level*(fading ? 1.26 : 1.18)));
      }
    }
    if (p.groups.heading && s.parent===backdrop.parent && t<55 && b>13 && width>30) {
      s.light ??= {};
      s.light.title_halo = [128,30,340,25];
      s.tone.title_halo = paper.map((x,i)=>Math.round((x-nib[i])*(reverse ? -0.55 : 0.61)));
    }
    if (border || heading || size < 2.5) {
      if (border) s.grain = [4,0.47,4,1.8,seed];
      continue;
    }
    const horizontal = background || width>2.8*height;
    const angle = horizontal ? 2 : height>width*2 ? 67 : [31,-38,42,-49][seed%4];
    const pitch = (size>25 ? 1.51 : 1.25) + (seed%17)*0.012;
    const edge = background || s.parent==="steam" || (s.parent==="moon" && size<14) ?
      0 : Math.min(0.48,size*0.051);
    s.hatch = { angle, pitch, edge, seed, curve:s.smooth && !background ? 0.24 : 0.025, ink:[...nib], paper:[...paper] };
    s.grain = [5,0.47,11,1.4,seed];
  }
  return p;
}
