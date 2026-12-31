import { mix, round } from "./draw.mjs";

// Choose a tube colour from the original pigment. Luminance controls how
// much light reaches each surface, independent of the hue of its tube.
function light([r, g, b]) {
  if (Math.max(r, g, b) - Math.min(r, g, b) < 30) return "69eeff";
  if (r >= g && r >= b) {
    if (g > b + 28 && g > r * .68 && b < 170) return "ffb538";
    return g > b + 35 ? "ff5149" : "ff2283";
  }
  return g > b ? "0dffc6" : r > g ? "ad46ff" : "19bbff";
}

function measure(points) {
  let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity, area = 0;
  for (let i = 0; i < points.length; i += 2) {
    const x = points[i], y = points[i + 1], j = (i + 2) % points.length;
    left = Math.min(x, left);
    right = Math.max(x, right);
    top = Math.min(y, top);
    bottom = Math.max(y, bottom);
    area += (x * points[j + 1] - y * points[j]) / 2;
  }
  return { w: right - left, h: bottom - top, area: Math.abs(area), winding: Math.sign(area) };
}

// Signed normal offsets work for either winding of a mirrored outline.
// Keep the extension at sharp corners bounded to avoid long spikes.
function widen(points, width) {
  const normals = [];
  for (let i = 0; i < points.length; i += 2) {
    const j = (i + 2) % points.length;
    const dx = points[j] - points[i], dy = points[j + 1] - points[i + 1];
    const d = Math.hypot(dx, dy) || 1;
    normals.push([dy / d, -dx / d]);
  }
  return normals.flatMap(([nx, ny], i) => {
    const [px, py] = normals.at(i - 1);
    const offset = width / Math.max(.6, 1 + px * nx + py * ny);
    return [round(points[2 * i] + (nx + px) * offset, 3),
            round(points[2 * i + 1] + (ny + py) * offset, 3)];
  });
}

export function neon(p) {
  const surfaces = {};
  let depth = 0;
  for (const [key, s] of Object.entries(p.surfaces).sort((a, b) => a[1].depth - b[1].depth)) {
    const { w, h, area, winding } = measure(s.outline);
    const [r, g, b] = s.tone.base, brightness = (r * .3 + g * .57 + b * .13) / 255;
    const lamp = light(s.tone.base);
    const large = w > 164 || h > 206 || area > 4400;
    const small = area < 28 || Math.min(w, h) < 2;
    const frame = s.parent === "paper", title = s.parent === "heading" || s.text;
    // Keep fine details and backgrounds legible without outlining every
    // speck, shadow, shaft of light or ripple in the scene.
    const outline = !frame && !title && !large && area > 50 && Math.min(w, h) > 3
      && !key.endsWith("_shadow") && s.outline.length < 120 && s.parent !== "lagoon";
    if (outline) {
      // Place geometry immediately behind the corresponding fill. Sharing
      // its group means that transforms also carry the new contours.
      const rim = (suffix, width, base) => {
        const edge = { parent: s.parent, depth: ++depth, outline: widen(s.outline, winding * width),
          tilt: false, tone: { base } };
        if (s.smooth) edge.smooth = true;
        surfaces[key + suffix] = edge;
      };
      if (area > 400 && Math.min(w, h) > 13) rim("_halo", 2.1, mix("160e2c", lamp, .48));
      rim("_neon", area > 440 ? 1.02 : .62, mix(lamp, "fff9e6", .43));
    }

    const power = large ? brightness ** 2 * .26 : small ? brightness ** 1.35 : brightness ** 1.3 * .57;
    s.tone.base = frame ? [6, 5, 23] : title ? [230, 255, 247] : mix("0a0928", lamp, power);
    for (const name of Object.keys(s.tone)) {
      if (name !== "base") s.tone[name] = s.tone[name].map(x => round(x * (large ? .33 : .62)));
    }
    if (s.grain) s.grain[0] = 1;
    if (outline) {
      // Quadratic shading brightens the ends of the form from within.
      s.rounded = true;
      s.tone.bend_x = mix("000000", lamp, .91);
      s.tone.bend_y = mix("000000", lamp, .85);
      s.tone.twist = [0, 0, 0];
    }
    s.depth = ++depth;
    surfaces[key] = s;
  }
  p.surfaces = surfaces;
  return p;
}
