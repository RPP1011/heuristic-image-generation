// All families expand to the shared editable scene format before rendering.
import { scene } from "./draw.mjs";
import { COLORS } from "./plan.mjs";
import { alpine } from "./worlds/alpine.mjs";
import { reef } from "./worlds/reef.mjs";
import { city } from "./worlds/city.mjs";
import { desert } from "./worlds/desert.mjs";

const worlds = { alpine, reef, city, desert };

export function buildWorld(spec) {
  const { kind, color } = spec.resolved;
  if (!Object.hasOwn(worlds, kind)) throw new Error("Unknown scene family");
  const p = scene();
  worlds[kind](p, spec, COLORS[color]);
  return p;
}
