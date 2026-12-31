import { Part, mix } from "../draw.mjs";
import { stream } from "../random.mjs";

// One light source sets both the disk position and the atmospheric glow.
const palettes = {
  dawn:   "373763 ab7193 ffb186 fff1bd ffd0bb 19334c",
  day:    "07537c 49aabe ffeabc fff3b1 fff6d8 12354e",
  sunset: "312c61 bb5470 ff9955 ffec9c ffaa81 222041",
  night:  "060e30 1c3d76 3bb8be fff2c6 4381a1 0c1530",
};

export function atmosphere(p, spec, base, x, y, radius) {
  const { time, title } = spec.resolved;
  const r = stream(spec.seed, "high_sky");
  const night = time === "night";
  const [zenith, middle, haze, disk, cloud, ink] = palettes[time].split(" ");
  const a = new Part(p, "sky");
  const blue = night ? [2, 26, 30] : [25, 19, 4];
  const red = night ? [31, 51, 41] : [67, 49, -9];
  const offset = [0, 2, 4].map(i =>
    parseInt(haze.slice(i,i+2),16) - parseInt(middle.slice(i,i+2),16));
  a.rect(-4, -4, 260, base + 3, zenith, {
    to: middle, grain: 3.5, name: "air", spots: {
      horizon: [128, base, 400, base * 0.28, offset],
      bloom: [x, y, radius * 1.38, radius * 1.15, red],
      halo: [x, y, radius * 2.8, radius * 2.2, blue],
    },
  });
  if (night) {
    for (let i = 0; i < 64; i++) {
      const u = r.uniform(5, 251), v = r.uniform(title ? 51 : 6, base - 35);
      if (Math.hypot(x - u, y - v) < radius * 1.22) continue;
      const size = r.choice([0.24, 0.48, 0.3, 0.35, 0.94]);
      a.star(u, v, size, size * 1.5, mix(disk, middle, r.uniform(0, 0.54)));
    }
  }
  const light = new Part(p, night ? "moon" : "sun", [x, y], radius, false, "sky");
  light.oval(0, 0, 1, 1, disk, { to: mix(disk, haze, 0.27), grain: 2, name: "disk" });
  if (night) {
    for (const [u, v, w] of [[-0.4, 0.32, 0.19], [-0.23, 0.55, 0.12], [0.52, -0.13, 0.2], [0.3, -0.35, 0.1]]) {
      light.oval(u, v, w, w, mix(disk, middle, 0.09));
    }
  }
  for (let i = 0; i < 8; i++) {
    const u = r.uniform(-62, 216);
    const h = r.uniform(2, 7), w = r.uniform(49, 105);
    const v = r.uniform(title ? 58 : 22, base - 7);
    const color = mix(cloud, middle, r.uniform(0.18, 0.55));
    a.shape([
      [u, v], [u + 0.24*w, v - 0.23*h], [u + 0.39*w, v - 0.8*h],
      [u + 0.44*w, v - h], [u + 0.61*w, v - h*0.4], [u + w, v],
      [u + w*0.41, v + 0.2*h],
    ], color, { to: cloud, grain: 2 });
    a.rect(u + w*0.18, v + 0.38*h, u + w*0.66, v + 0.38*h + 0.43, cloud);
  }
  return { night, zenith, middle, haze, cloud, disk, ink, x, y };
}

// Small surface accents shared by water, stone and buildings.
export function glint(a, x, y, w, h, col) {
  a.shape([[x-w, y], [x-w*0.2, y-h*0.45], [x+w, y-h*0.08], [x+w*0.2, y+h*0.56]], col);
}
