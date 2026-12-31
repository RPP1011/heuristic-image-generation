// Native ES module entry point. Both steps return editable, serializable data.
import { Part, scene } from "./draw.mjs";
import { colors, islands, sky, water } from "./weather.mjs";
import { birds, foreground, landmark, sails, shore } from "./subjects.mjs";

import { buildWorld } from "./worlds.mjs";
import { neon } from "./neon.mjs";
import { ink } from "./ink.mjs";
import { cutPaper } from "./paper.mjs";
import { table } from "./table.mjs";
import { space } from "./space.mjs";

export { plan } from "./plan.mjs";

function coast(spec) {
  const c = colors(spec.resolved.time);
  const p = scene();
  sky(p, spec, c);
  islands(p, spec, c);
  water(p, spec, c);
  shore(p, spec, c);
  landmark(p, spec, c);
  sails(p, spec, c);
  birds(p, spec);
  foreground(p, spec, c);

  return p;
}

export function build(spec) {
  const { kind, time, title } = spec.resolved;
  const p = !kind ? coast(spec) : kind === "table" ? table(spec)
    : kind === "space" ? space(spec) : buildWorld(spec);
  const dark = (kind === "reef" || kind === "table") && time !== "night";
  const type = !kind ? colors(time).type : dark ? "103553" : "fff3d1";
  if (title) {
    const a = new Part(p, "heading", [128, 33]);
    const w = Math.min(103, 10 * Array.from(title).length);
    a.rect(-w, -11, w, 11, type, {
      text: { value: title.toUpperCase(), fit: "stretch", font: "sans-bold" },
      name: "title",
    });
    a.star(0, 19, 4, 4.5, type);
    for (const [u, v] of [[-39, -7], [7, 39]]) a.rect(u, 18.72, v, 19.28, type);
  }
  const paper = new Part(p, "paper");
  for (const edge of [[0, 0, 256, 8], [0, 248, 256, 256], [0, 8, 8, 248], [248, 8, 256, 248]]) {
    paper.rect(...edge, "fff1d2", { grain: 2 });
  }
  switch (spec.resolved.style) {
    case "ink": return ink(p);
    case "paper": return cutPaper(p);
    case "neon": return neon(p);
    case "poster": case undefined: return p;
    default: throw Error("Unknown illustration style");
  }
}
