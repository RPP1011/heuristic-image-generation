// Geometry is expressed in the shared 256-unit coordinate system.
function nearestEven(n) {
  const lo = Math.floor(n);
  return n - lo === 0.5 && lo % 2 === 0 ? lo : Math.round(n);
}

// Python rounds exact ties to even. A binary float can be an exact decimal
// half-step only if it becomes integral after multiplying by 2^(digits + 1).
export function round(n, digits = 0) {
  if (digits === 0) return nearestEven(n) || 0;
  if (Number.isInteger(n * 2 ** (digits + 1))) {
    const scale = 10 ** digits;
    return nearestEven(n * scale) / scale || 0;
  }
  return Number(n.toFixed(digits)) || 0;
}

function crc32(ascii) {
  let crc = -1;
  for (let i = 0; i < ascii.length; i++) {
    crc ^= ascii.charCodeAt(i);
    for (let j = 0; j < 8; j++) crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
  }
  return ~crc >>> 0;
}

function rgb(color) {
  if (typeof color === "string") {
    return [0, 2, 4].map(i => parseInt(color.slice(i, i + 2), 16));
  }
  return color.map(x => round(Math.max(0, Math.min(255, x))));
}

export function mix(a, b, t) {
  const end = rgb(b);
  return rgb(rgb(a).map((x, i) => x * (1 - t) + end[i] * t));
}

export function scene() {
  return { units: "px at 256 square", groups: { world: { pivot: [128, 128] } }, surfaces: {} };
}

export class Part {
  constructor(p, name, origin = [0, 0], scale = 1, mirror = false, parent = "world") {
    this.scene = p;
    this.name = name;
    [this.x, this.y] = origin;
    this.scale = scale;
    this.dir = mirror ? -1 : 1;
    this.count = 0;
    if (!(parent in p.groups) || name in p.groups) throw new Error("Invalid group " + name);
    p.groups[name] = { parent, pivot: [...origin], turn_deg: 0, shift: [0, 0], scale: 1 };
  }

  // One shared palette entry per stripe color. Bind pitch in construction
  // units, just like the dimensions passed to shape(), oval() and rect().
  stripes(base, pitch, angle = 0, bend = 0) {
    const [r,g,b] = rgb(base);
    const dark = (r+2*g+b)/4 > 184;
    const use = dark ? "navy" : "ivory";
    this.scene.patterns ??= {};
    this.scene.patterns[use] ??= {
      type:"stripes", color:dark ? [23,44,72] : [255,240,192], duty:.36, pitch:12,
    };
    return {use,pitch:round(pitch*this.scale,3),angle:angle*this.dir,bend:bend*this.dir};
  }

  pt(x, y) {
    return [round(this.x + x * this.scale * this.dir, 3), round(this.y + y * this.scale, 3)];
  }

  shape(points, color, { name, to, side, smooth, grain, spots, text, pattern } = {}) {
    this.count++;
    const key = this.name + "_" + (name || String(this.count).padStart(3, "0"));
    const { surfaces } = this.scene;
    if (key in surfaces) throw new Error("Duplicate surface " + key);
    const data = {
      parent: this.name,
      depth: Object.keys(surfaces).length + 1,
      outline: points.flatMap(([x, y]) => this.pt(x, y)),
      tilt: to != null,
    };
    const tone = { base: rgb(color) };
    if (data.tilt) {
      const delta = rgb(to).map((x, i) => x - tone.base[i]);
      tone.base = mix(color, to, 0.5);
      tone.down = side ? [0, 0, 0] : delta;
      tone.across = side ? delta.map(v => v * this.dir || 0) : [0, 0, 0];
    }
    if (pattern !== undefined) data.pattern = pattern;
    if (smooth) data.smooth = true;
    if (grain) data.grain = [grain, 0.51, 11, 1.45, crc32(key)];
    if (spots) {
      data.light = {};
      for (const [key, [x, y, w, h, delta]] of Object.entries(spots)) {
        data.light[key] = [...this.pt(x, y), round(w * this.scale, 4), round(h * this.scale, 4)];
        tone[key] = delta;
      }
    }
    if (text) data.text = text;
    data.tone = tone;
    surfaces[key] = data;
  }

  rect(x, y, right, bottom, color, style) {
    this.shape([[x, y], [right, y], [right, bottom], [x, bottom]], color, style);
  }

  oval(x, y, w, h, color, style) {
    const points = Array.from({ length: 16 }, (_, i) => {
      const a = i * Math.PI / 8;
      return [x + w * Math.cos(a), y + h * Math.sin(a)];
    });
    this.shape(points, color, { smooth: true, ...style });
  }

  stroke(x, y, u, v, width, color, style) {
    const d = Math.hypot(u - x, v - y);
    const a = width * (v - y) / (2 * d), b = width * (x - u) / (2 * d);
    this.shape([[x + a, y + b], [u + a, v + b], [u - a, v - b], [x - a, y - b]], color, style);
  }

  star(x, y, w, h, color) {
    this.shape([
      [x - w, y], [x - w * 0.2, y - h * 0.2], [x, y - h], [x + w * 0.2, y - h * 0.2],
      [x + w, y], [x + w * 0.2, y + h * 0.2], [x, y + h], [x - w * 0.2, y + h * 0.2],
    ], color);
  }
}
