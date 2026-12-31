import { Part, mix } from "./draw.mjs";
import { stream } from "./random.mjs";

const SWATCHES = {
  sunset: "38889a f98957 fff1ae ffc77c d66551 49a8aa 083852 18384a ffe9b6 fff1cc",
  night:  "101c3e 37899a fff4cb 577798 23395a 246281 071a37 0a1930 9fd5d2 fff0c7",
  day:    "1979a0 b2e5d8 fff8d8 fffff0 88bec1 2ebfb8 073956 123550 fff9d3 fff4c3",
  dawn:   "655797 ffb586 fff3d1 ffc4aa 936184 709bac 26335b 342b49 ffe2b5 fff1d6",
};

export function colors(time) {
  const names = ["sky", "haze", "sun", "cloud", "shade", "water", "deep", "rock", "foam", "type"];
  return Object.fromEntries(SWATCHES[time].split(" ").map((color, i) => [names[i], color]));
}

export function sky(p, plan, c) {
  const { horizon: h, light_disk: [x, y, r] } = plan.geometry;
  const { time } = plan.resolved;
  const dark = time === "night";
  const a = new Part(p, "sky");
  const glow = {
    sunset: [68, 16, -3], night: [9, 33, 41], day: [26, 19, 10], dawn: [54, 19, 1],
  }[time];
  a.rect(-4, -4, 260, h + 4, c.sky, {
    to: c.haze, grain: 4.2, name: "atmosphere",
    spots: {
      glow: [x, y, 53, 40, glow],
      horizon: [138, h, 186, 17, dark ? [4, 9, 13] : [19, -16, -19]],
      azure: [214, 31, 92, 39, dark ? [-8, 0, 12] : [-37, 12, 26]],
    },
  });
  const rng = stream(plan.seed, "sky");
  if (dark) {
    for (let i = 0; i < 42; i++) {
      const u = rng.randint(14, 244), v = rng.uniform(53, 133);
      if ((x - u) ** 2 + (y - v) ** 2 > r * r * 1.2) {
        const size = rng.choice([0.14, 0.2, 0.28, 0.35, 0.8]);
        a.star(u, v, size, size * 1.28, mix(c.sun, c.sky, rng.uniform(0.06, 0.36)));
      }
    }
  }
  const disk = new Part(p, dark ? "moon" : "sun", [x, y], 1, false, "sky");
  disk.oval(0, 0, r, r, c.sun, {
    to: mix(c.sun, c.cloud, dark ? 0.16 : 0.32), grain: 2.6, name: "disk",
  });
  if (dark) {
    for (const [i, j, w] of [
      [-0.48, -0.1, 0.12], [-0.32, -0.33, 0.16], [0.3, 0.5, 0.18],
      [-0.17, 0.59, 0.07], [0.52, 0.12, 0.09],
    ]) {
      disk.oval(i * r, j * r, r * w, r * w, mix(c.sun, c.shade, 0.1));
    }
  }
  // Wind draws clouds out into thin bars, with a warmer lower edge.
  for (const [u, baseline, w, t] of [
    [-4, y - 23, 65, 5], [x - 47, y - 8, 40, 2.5], [x + 12, y + 12, 58, 3.3],
    [x - 103, y + 14, 89, 4.2], [165, h - 32, 96, 5.3], [203, 76, 72, 5.8],
    [-7, h - 13, 77, 2.1],
  ]) {
    if (rng.random() < 0.15) continue;
    const v = baseline + rng.uniform(-3, 3);
    const top = mix(c.cloud, c.shade, rng.uniform(0.18, 0.68));
    a.shape([
      [u, v], [u + w * 0.22, v - t * 0.5], [u + w * 0.34, v - t * 0.64],
      [u + w * 0.42, v - t], [u + w * 0.62, v - t * 0.8], [u + w * 0.72, v - t * 0.45],
      [u + w * 0.83, v - t * 0.5], [u + w, v + t * 0.24], [u + w * 0.35, v + t * 0.33],
    ], top, { to: c.cloud, grain: 2 });
    for (let i = 0; i < 2; i++) {
      const at = u + w * rng.uniform(0.25, 0.85);
      a.rect(at, v + t * 0.72, at + w * 0.3, v + t * 0.72 + 0.4, c.cloud);
    }
  }
}

export function islands(p, plan, c) {
  const h = plan.geometry.horizon;
  const rng = stream(plan.seed, "islands");
  const a = new Part(p, "islands");
  for (let level = 0; level < 3; level++) {
    const coast = [[-5, h + 1]];
    for (let i = 0; i < 268; i += 9) {
      const j = i + rng.uniform(-2, 2);
      const height = 4 + (Math.abs(i - 115) / 117) ** 1.5 * 23 + rng.uniform(-3, 4);
      coast.push([j, h - height * [1.22, 0.73, 0.41][level] + level * 1.9]);
    }
    coast.push([268, h + 3], [-5, h + 3]);
    const tint = mix(c.rock, c.shade, [0.67, 0.4, 0.15][level]);
    a.shape(coast, tint, { to: mix(tint, c.haze, 0.25), grain: 3 });
  }
}

export function water(p, plan, c) {
  const { horizon: h, light_disk: [dx] } = plan.geometry;
  const rng = stream(plan.seed, "waves");
  const a = new Part(p, "sea", [0, h]);
  const night = plan.resolved.time === "night";
  a.rect(-5, 0, 261, 260 - h, c.water, {
    to: c.deep, grain: 5, name: "depth",
    spots: {
      light: [dx, 4, 30, 41, night ? [48, 42, 32] : [81, 39, 4]],
      shallow: [170, 33, 50, 45, [-16, 20, 16]],
    },
  });

  function wave(u, v, w, t, color) {
    a.shape([
      [u - w, v], [u - 0.37 * w, v - t * 0.5], [u + w * 0.6, v - t * 0.26],
      [u + w, v], [u + w * 0.36, v + t * 0.44], [u - w * 0.29, v + t * 0.5],
    ], color);
  }

  for (let i = 0; i < 66; i++) {
    const u = rng.uniform(0, 256), z = rng.random();
    const v = (250 - h) * z;
    const base = mix(c.water, c.deep, z);
    const color = mix(base, rng.choice([c.foam, c.water, c.deep]), rng.uniform(0.1, 0.44));
    wave(u, v, rng.uniform(3, 21) + z * 7, rng.uniform(0.21, 0.74) + 1.1 * z, color);
  }
  a.rect(-2, 0, 258, 0.52, mix(c.foam, c.water, 0.23));
  // The reflection follows the horizontal position of the sun or moon.
  for (let i = 0; i < 44; i++) {
    const z = (i / 44) ** 1.7;
    const v = z * (249 - h);
    const u = dx + rng.uniform(-1, 1) * (8 + 26 * z);
    const w = (17 - 11 * z) * rng.uniform(0.25, 1.3);
    const bright = mix(c.sun, night ? c.foam : c.cloud, rng.random());
    wave(u, v, w, rng.uniform(0.32, 1.15) + z * 0.6, mix(bright, c.water, 0.05 + z * 0.47));
  }
  for (const [u, v] of [[-18, 27], [12, 5], [19, 47], [-27, 67]]) {
    a.star(dx + u, v, 1.25, 2, c.sun);
  }
}
