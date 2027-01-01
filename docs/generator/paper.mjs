// A cut and its backing are ordinary surfaces on the same moving part.
// The only inputs are the outlines and materials of the authored scene.
import { round } from "./draw.mjs";

const stock = [
  "201f36", "214862", "436e9c", "86adc2", "227475", "55b7a8", "b1dccc",
  "799648", "873647", "da493d", "ed8041", "f1b737", "eea288", "f7d69e", "fff3d7"
].map(s => s.match(/../g).map(hex => parseInt(hex, 16)));
const ink = stock[0], leaf = stock[7], cream = stock.at(-1);

function paper(rgb) {
  let best, score = Infinity;
  for (const color of stock) {
    if (color === leaf && rgb[1] < Math.max(rgb[0],rgb[2]) + 12) continue;
    const [r,g,b] = color.map((v,i) => v-rgb[i]);
    const distance = r*r + 1.4*g*g + b*b;
    if (distance < score) { best = color; score = distance; }
  }
  return [...best];
}

function bounds(points) {
  let x = Infinity, y = Infinity, r = -Infinity, b = -Infinity, area = 0;
  for (let i = 0, j = points.length-2; i < points.length; j = i, i += 2) {
    const u = points[i], v = points[i+1];
    x = Math.min(x,u); y = Math.min(y,v); r = Math.max(r,u); b = Math.max(b,v);
    area += points[j]*v - points[j+1]*u;
  }
  return {x,y,r,b,area:Math.abs(area)/2};
}

function offset(points, dx, dy) {
  return points.map((v,i) => round(v + (i%2 ? dy : dx), 3));
}

// Fold the right edge of a glazed or rounded piece. Intersections share
// the polygon's own boundary, so the fold cannot protrude from the cut.
function fold(points, {x,y,r,b}) {
  const d = i => points[i] - (.35*x + .65*r) + .24*(points[i+1]-(y+b)/2);
  const result = [];
  for (let i = 0, j = points.length-2; i < points.length; j = i, i += 2) {
    const a = d(j), c = d(i);
    if ((a > 0) !== (c > 0)) {
      for (const k of [0,1]) result.push(round(points[j+k]+(points[i+k]-points[j+k])*a/(a-c), 3));
    }
    if (c > 0) result.push(points[i], points[i+1]);
  }
  return result;
}

// Replace a continuous sky or water gradient by three overlapping pieces. Use
// the original sky and horizon colors to keep dawn separate from night.
function bands(key, source, cut, box, piece, surfaces) {
  const {x,y,r,b} = box;
  const {depth,tone} = source;
  const sample = (t,glow=0) => paper(tone.base.map((value,i) =>
    value + (t-.5)*tone.down[i] + glow*(tone.horizon?.[i] ?? 0)));
  cut.tone.base = sample(.08);
  for (const [i,t] of [.45,.73].entries()) {
    const top = Array.from({length:17},(_,j) => [
      round(x + (r-x)*j/16,2),
      round(y + t*(b-y) + 4*Math.sin(j*.68 + 2*i) + 1.4*Math.sin(j*4.3),2)
    ]);
    const edge = [...top.flat(),r,b,x,b];
    surfaces[key+"_band_"+i] = piece(edge, sample(i ? 1 : .68, i ? .78 : .1), depth+(i+1)*.1);
  }
}

export function cutPaper(p) {
  const surfaces = {};
  for (const [key,source] of Object.entries(p.surfaces)) {
    const {parent,depth,outline,text} = source;
    const frame = parent === "paper", heading = parent === "heading";
    const {x,y,r,b,area} = bounds(outline);
    const {base,across,down} = source.tone;
    const sunlight = source.light || parent.startsWith("flower_") || parent === "lagoon";
    const paperTone = sunlight && source.tilt
      ? base.map((v,i) => v+.45*Math.abs(across[i]+down[i])) : base;
    const color = frame ? cream : text ? ink : paper(paperTone);
    const seed = source.grain?.[4] ?? Math.round(depth*137);
    const piece = (points,base,z) => ({
      parent, depth:z, outline:points, tilt:false, tone:{base:[...base]},
      grain:[8, .36, seed%180, 2.4, seed],
    });
    const cut = piece(outline,color,depth);
    if (source.pattern !== undefined) cut.pattern = source.pattern;
    if (text) {
      cut.text = text;
      // Leave a narrow margin around a title of any length.
      const strip = [x-6,y-3,x+2,y-5,r+7,y-4,r+5,b+4,x-5,b+3];
      surfaces[key+"_under"] = piece(offset(strip,1.6,2.1),ink,depth-.5);
      surfaces[key+"_label"] = piece(strip,cream,depth-.25);
    }
    // A smaller backing separates pale flower petals against a sunlit wall.
    // Keep surface detail, sparks, bubbles and fine rigging flat.
    const petal = parent.startsWith("flower_") && source.smooth && source.tilt && area > 35;
    const lift = !frame && !heading && area >= 146 && area < 23500 &&
      Math.min(r-x,b-y) > 6 && !key.endsWith("_shadow") &&
      !["space","lagoon","window_light","table","sky","river","sea","steam"].includes(parent);
    if (lift || petal) {
      const height = petal ? .35 : area > 680 ? 1 : .64;
      surfaces[key+"_under"] = piece(offset(outline,1.9*height,2.6*height),ink,depth-.5);
      if (!petal) surfaces[key+"_edge"] = piece(offset(outline,-.45*height,-.7*height),cream,depth-.25);
    }
    surfaces[key] = cut;
    if ((parent === "sky" || parent === "lagoon") && down && area > 22500 && outline.length === 8) {
      bands(key, source, cut, {x,y,r,b}, piece, surfaces);
    }
    if (lift && source.light && area > 260 && !key.includes("_panel_")) {
      const flap = fold(outline,{x,y,r,b});
      const shade = paper(color.map((v,i) => .58*v + .42*ink[i]));
      if (flap.length >= 6 && shade.some((v,i) => v !== color[i])) {
        surfaces[key+"_fold"] = piece(flap,shade,depth+.25);
      }
    }
  }
  return {...p,surfaces};
}
