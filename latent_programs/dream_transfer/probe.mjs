// Measure material responses on training words accepted by the existing planner.
import { readFileSync } from "node:fs";
import { plan, build } from "../../docs/generator/index.mjs";
import { COLORS } from "../../docs/generator/plan.mjs";

const {words, seed} = JSON.parse(readFileSync(0));
const probes = [];
for (const word of words) {
  let original;
  try { original = plan(word, seed); } catch { continue; }
  const views = Object.keys(COLORS).map(color => build(plan(color + " " + word, seed)));
  for (const [key, surf] of Object.entries(views[0].surfaces)) {
    const values = views.map(view => view.surfaces[key]?.tone.base);
    if (values.some(x => !x)) continue;
    if (new Set(values.map(String)).size > 1)
      probes.push({word, group: surf.parent, key, values});
  }
}
console.log(JSON.stringify({palette: Object.keys(COLORS), probes}));
