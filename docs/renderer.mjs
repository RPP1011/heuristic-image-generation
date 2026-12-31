// Direct postcard renderer. Resolve visibility first, then evaluate one material
// per sample in the winning group's rest frame. No separate RGB layers.
import { roundTrip } from "./codec.mjs";

const radians = Math.PI / 180;
const pair = p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite);
const clamp = x => Math.max(0, Math.min(255, x));

function transform(groups, name) {
  // [a, b, x, y] maps (u,v) to (a*u + b*v + x, a*v - b*u + y).
  let a = 1, b = 0, x = 0, y = 0;
  const seen = new Set();
  while (name != null) {
    if (!Object.hasOwn(groups, name) || seen.has(name)) throw Error("Missing or circular group " + name);
    seen.add(name);
    const { pivot, shift = [0, 0], scale = 1, turn_deg = 0, parent } = groups[name];
    if (!pair(pivot) || !pair(shift) || !(scale > 0) || !Number.isFinite(scale) || !Number.isFinite(turn_deg))
      throw Error("Invalid group transform for " + name);
    const c = scale * Math.cos(turn_deg * radians), s = scale * Math.sin(turn_deg * radians);
    const [u, v] = pivot, dx = x - u, dy = y - v;
    [a, b, x, y] = [c*a - s*b, s*a + c*b, u + shift[0] + c*dx + s*dy, v + shift[1] + c*dy - s*dx];
    name = parent;
  }
  return {a, b, x, y};
}

function smooth(points) {
  const result = [], n = points.length;
  for (let i = 0; i < n; i++) {
    const a = points[(i+n-1)%n], b = points[i], c = points[(i+1)%n], d = points[(i+2)%n];
    for (let j = 0; j < 8; j++) {
      const t = j / 8;
      result.push(b.map((v,k) => v + 0.5*t*(c[k]-a[k] + t*((2*a[k]-5*v+4*c[k]-d[k]) +
        t*(3*v-3*c[k]+d[k]-a[k])))));
    }
  }
  return result;
}

// Even-odd scanlines including the boundary. Round the vertex rows and use
// eight fractional x bits as in the Python renderer's fixed-point fillPoly.
function polygon(ids, n, points, id) {
  const edges = [];
  let first = n, last = -1;
  function span(y, x0, x1) {
    if (y < 0 || y >= n || x0 >= n || x1 < 0 || x0 > x1) return;
    ids.fill(id, y*n + Math.max(0, x0), y*n + Math.min(n, x1+1));
  }
  const vertices = points.map(([x,y]) => [Math.round((x-.5)*256)/256, Math.floor(y)]);
  let [x0, y0] = vertices.at(-1);
  for (const [x1, y1] of vertices) {
    const dx = x1-x0, dy = y1-y0;
    if (dy === 0) span(y0, Math.round(Math.min(x0,x1)), Math.round(Math.max(x0,x1)));
    else {
      const top = Math.min(y0,y1), bottom = Math.max(y0,y1);
      const slope = dx/dy;
      edges.push({ top, bottom, x: dy > 0 ? x0 : x1, slope });
      first = Math.min(first, top);
      last = Math.max(last, bottom);
      for (let y = Math.max(0,top); y <= Math.min(n-1,bottom); y++) {
        const x = x0 + (y-y0)*slope;
        // Include the nearest row along shallow edges, keeping thin rigging visible.
        const l = Math.max(Math.min(x0,x1), x - Math.abs(slope)/2);
        const r = Math.min(Math.max(x0,x1), x + Math.abs(slope)/2);
        span(y, Math.min(Math.round(x), Math.ceil(l)), Math.max(Math.round(x), Math.floor(r)));
      }
    }
    x0 = x1;
    y0 = y1;
  }
  const cuts = [];
  for (let y = Math.max(first,0); y < Math.min(last,n); y++) {
    cuts.length = 0;
    for (const e of edges) {
      if (y >= e.top && y < e.bottom) cuts.push(e.x + (y-e.top)*e.slope);
    }
    cuts.sort((a,b) => a-b);
    for (let i = 1; i < cuts.length; i += 2) span(y, Math.ceil(cuts[i-1]), Math.floor(cuts[i]));
  }
}

function textIds(ids, n, frame, text, id, supported) {
  const { value, font = "sans", fit = "contain", align = "center", arch = 0 } = text;
  if (typeof value !== "string" || [...value].length > 512 || /[\r\n]/.test(value) ||
      !["sans","sans-bold"].includes(font) || !["contain","stretch"].includes(fit) ||
      !["left","center","right"].includes(align) || !Number.isFinite(arch) || Math.abs(arch) >= 1)
    throw Error("Use a single line of up to 512 characters, a bundled font and a valid text frame.");
  const line = value.normalize("NFC");
  if (!line.trim()) return;
  for (const ch of line) {
    if (supported && !supported.has(ch.codePointAt(0))) throw Error("Unsupported title character “" + ch + "”.");
  }
  const [a,b,c,d] = frame;
  const ux = b[0]-a[0], uy = b[1]-a[1], vx = d[0]-a[0], vy = d[1]-a[1];
  const det = ux*vy - uy*vx;
  if (det <= 0 || Math.hypot(c[0]-d[0]-ux, c[1]-d[1]-uy) > 1e-4)
    throw Error("A postcard title needs a clockwise parallelogram.");
  // The browser rasterizes glyph coverage only. Holes leave the old IDs intact.
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  let size = 384, w, h, baseline;
  function style() {
    ctx.font = (font === "sans-bold" ? "700 " : "400 ") + size + 'px "Poster Sans"';
    ctx.fontKerning = "none";
    ctx.direction = "ltr";
  }
  for (;;) {
    style();
    const m = ctx.measureText(line);
    baseline = Math.ceil(m.actualBoundingBoxAscent);
    w = Math.ceil(m.width);
    h = baseline + Math.ceil(m.actualBoundingBoxDescent);
    if (w <= 8192 && w*h <= 4000000) break;
    size /= 2;
  }
  if (w < 1 || h < 1) return;
  canvas.width = w;
  canvas.height = h;
  style();
  ctx.fillText(line, 0, baseline);
  const mask = ctx.getImageData(0,0,w,h).data;
  const ratio = w/h * Math.hypot(vx,vy)/Math.hypot(ux,uy);
  const width = fit === "contain" ? Math.min(1,(1-Math.abs(arch))*ratio) : 1;
  const height = Math.min(1-Math.abs(arch), fit === "contain" ? 1/ratio : 1);
  const left = (1-width)*({left:0, center:.5, right:1}[align]);
  const xs = frame.map(p=>p[0]), ys = frame.map(p=>p[1]);
  const x0 = Math.max(0,Math.floor(Math.min(...xs))), x1 = Math.min(n,Math.ceil(Math.max(...xs)));
  const y0 = Math.max(0,Math.floor(Math.min(...ys))), y1 = Math.min(n,Math.ceil(Math.max(...ys)));
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    const dx = x+.5-a[0], dy = y+.5-a[1];
    const u = ((dx*vy-dy*vx)/det-left)/width;
    const top = (1-height-Math.abs(arch))/2 + Math.max(0,-arch) + arch*(2*u-1)**2;
    const v = ((dy*ux-dx*uy)/det-top)/height;
    if (u >= 0 && v >= 0 && u < 1 && v < 1 && mask[4*(Math.floor(v*h)*w+Math.floor(u*w))+3] >= 128)
      ids[y*n+x] = id;
  }
}

// Fixed normal random table, addressed via a per-material hash. Same three
// octaves as Python, with a different PRNG and smooth bilinear interpolation.
const noise = new Float32Array(65536);
let state = 123;
function uniform() {
  state = (Math.imul(state,1664525) + 1013904223) >>> 0;
  return (state+.5)/4294967296;
}
for (let i = 0; i < noise.length; i++) noise[i] = Math.sqrt(-2*Math.log(uniform()))*Math.cos(2*Math.PI*uniform());

function lattice(u, v, seed) {
  const x = Math.floor(u), y = Math.floor(v);
  const du = u-x, dv = v-y;
  const a = du*du*(3-2*du), b = dv*dv*(3-2*dv);
  const index = seed + Math.imul(x,1291) + Math.imul(y,7919);
  return (noise[index & 65535]*(1-a) + noise[(index+1291) & 65535]*a)*(1-b) +
         (noise[(index+7919) & 65535]*(1-a) + noise[(index+9210) & 65535]*a)*b;
}

function material(o, local, m) {
  const {a,b,x,y} = m, det = a*a+b*b;
  const xs = local.map(p=>p[0]), ys = local.map(p=>p[1]);
  const l = Math.min(...xs), t = Math.min(...ys), r = Math.max(...xs), bottom = Math.max(...ys);
  if (o.section || o.marks || o.shadow_from) throw Error("This browser renderer supports postcard materials only.");
  function color(key) {
    const rgb = o.tone?.[key];
    if (!Array.isArray(rgb) || rgb.length !== 3 || !rgb.every(Number.isFinite)) throw Error("Invalid tone " + key);
    return rgb;
  }
  const lights = Object.entries(o.light ?? {}).map(([key,spot]) => {
    if (![4,5].includes(spot.length) || !spot.every(Number.isFinite) || spot[2]<=0 || spot[3]<=0)
      throw Error("Invalid light " + key);
    const [cx,cy,sx,sy,angle=0] = spot;
    return {cx,cy,sx,sy,c:Math.cos(angle*radians),s:Math.sin(angle*radians),rgb:color(key)};
  });
  const [strength,scale,angle,aspect,seed] = o.grain ?? [0,1,0,1,0];
  if (![strength,scale,angle,aspect,seed].every(Number.isFinite) || scale <= 0 || aspect <= 0)
    throw Error("Invalid grain");
  const tilt = o.tilt ?? !o.text;
  return {
    a:a/det, b:b/det, x,y, cx:(l+r)/2, cy:(t+bottom)/2, w:Math.max(1,r-l), h:Math.max(1,bottom-t),
    base:color("base"), across:tilt && color("across"), down:tilt && color("down"),
    bx:o.rounded && color("bend_x"), by:o.rounded && color("bend_y"), twist:o.rounded && color("twist"),
    lights, strength, seed, c:Math.cos(angle*radians)/scale, s:Math.sin(angle*radians)/scale, aspect,
  };
}

export function visibility(scene, size, supported) {
  if (!Number.isInteger(size) || size < 1 || size > 2048) throw Error("Use an image size between 1 and 2048.");
  const n = size*2, scale = n/256;
  const ids = new Uint16Array(n*n), materials = [null];
  const objects = Object.values(scene.surfaces);
  if (objects.length > 65535) throw Error("Too many surfaces.");
  let depth = -Infinity;
  for (const o of objects.sort((a,b) => a.depth-b.depth)) {
    if (!Number.isFinite(o.depth) || o.depth === depth) throw Error("Give every surface a unique numeric depth.");
    depth = o.depth;
    const m = transform(scene.groups, o.parent);
    const local = [];
    if (!o.parent || !Array.isArray(o.outline) || o.outline.length < 6 || o.outline.length%2 ||
        !o.outline.every(Number.isFinite)) throw Error("Use a parent and at least three points per surface.");
    for (let i = 0; i < o.outline.length; i += 2) local.push([o.outline[i],o.outline[i+1]]);
    const pts = (o.smooth ? smooth(local) : local).map(([x,y]) =>
      [scale*(m.a*x + m.b*y + m.x), scale*(m.a*y - m.b*x + m.y)]);
    if (!pts.every(pair)) throw Error("Invalid surface transform.");
    const id = materials.push(material(o,local,m))-1;
    if (o.text) {
      if (pts.length !== 4) throw Error("Use four corners for the title.");
      textIds(ids,n,pts,o.text,id,supported);
    } else polygon(ids,n,pts,id);
  }
  if (ids.includes(0)) throw Error("Some pixels have no surface. Keep the background covering the entire view.");
  return {ids, materials};
}

function sample(m, wx, wy, field, i) {
  const dx = wx-m.x, dy = wy-m.y;
  const x = dx*m.a - dy*m.b, y = dy*m.a + dx*m.b;
  let red = m.base[0], green = m.base[1], blue = m.base[2];
  if (m.across || m.bx) {
    const u = (x-m.cx)/m.w, v = (y-m.cy)/m.h;
    if (m.across) {
      red   += u*m.across[0] + v*m.down[0];
      green += u*m.across[1] + v*m.down[1];
      blue  += u*m.across[2] + v*m.down[2];
    }
    if (m.bx) {
      red   += u*u*m.bx[0] + v*v*m.by[0] + u*v*m.twist[0];
      green += u*u*m.bx[1] + v*v*m.by[1] + u*v*m.twist[1];
      blue  += u*u*m.bx[2] + v*v*m.by[2] + u*v*m.twist[2];
    }
  }
  for (const s of m.lights) {
    const px = x-s.cx, py = y-s.cy;
    const u = (px*s.c+py*s.s)/s.sx, v = (py*s.c-px*s.s)/s.sy;
    const amount = Math.exp(-.5*(u*u+v*v));
    red += amount*s.rgb[0]; green += amount*s.rgb[1]; blue += amount*s.rgb[2];
  }
  if (m.strength) {
    const u = (x*m.c+y*m.s)/m.aspect, v = y*m.c-x*m.s;
    const grain = m.strength*(.9*lattice(u,v,m.seed) + .55*lattice(2*u,2*v,m.seed+20113) +
                              .35*lattice(.5*u,.5*v,m.seed+43721));
    red += grain; green += grain; blue += grain;
  }
  field[i] += .25*clamp(red);
  field[i+1] += .25*clamp(green);
  field[i+2] += .25*clamp(blue);
}

export async function render(scene, size, { supported, book, progress } = {}) {
  const {ids,materials} = visibility(scene,size,supported);
  const n = size*2, step = 256/n;
  const field = new Float32Array(size*size*3);
  let start = performance.now();
  for (let y = 0; y < n; y++) {
    const row = (y>>1)*size, wy = (y+.5)*step;
    for (let x = 0; x < n; x++)
      sample(materials[ids[y*n+x]],(x+.5)*step,wy,field,3*(row+(x>>1)));
    if (progress && y%16 === 15 && performance.now()-start > 32) {
      await progress(y/n*(book ? .6 : 1));
      start = performance.now();
    }
  }
  const tokens = book && await roundTrip(field,size,book,progress);
  const bytes = new Uint8ClampedArray(size*size*4);
  for (let i=0, j=0; i<field.length; i+=3,j+=4) {
    bytes[j] = field[i]; bytes[j+1] = field[i+1]; bytes[j+2] = field[i+2]; bytes[j+3] = 255;
  }
  return {bytes,tokens};
}
