// Export editable subtrees of the existing poster programs. No drawing code here.
import { pathToFileURL } from "node:url";
import { build, plan } from "../../docs/generator/index.mjs";

const sources = {
  coast: "A red lighthouse with one blue sailboat and one black gull at sunset",
  alpine: "A train with two carriages on the right",
  reef: "Two tropical fish on a reef",
  stripes: "One striped tropical fish",
  city: "A blue skyscraper at night",
  desert: "A hot air balloon",
  table: "A blue vase, a teal mug and a red apple",
  flowers: "A vase with three orange daisies",
  space: "A red rocket with a ringed planet and one moon",
};

// A few builders put several objects into one group. When selecting a slice,
// require the original group length to catch accidental shifts in the recipe.
// Indices are zero-based within the parent, sorted by depth.
function span(expected, start, count) {
  return (keys) => {
    if (keys.length !== expected || start < 0 || start + count > expected)
      throw Error("Poster surfaces changed near " + keys[0] + ". Check the selection.");
    return keys.slice(start, start + count);
  };
}

const recipes = [
  // The lighthouse group also draws five fence strokes. The first and last
  // boat surfaces belong to the water. Neither follows the free object.
  ["lighthouse", "coast", "lighthouse", ["lighthouses"], keys => [
    ...span(36, 0, 16)(keys), ...keys.slice(21),
  ]],
  ["cottage", "coast", "cottage", ["cottages", "house", "houses"]],
  ["sailboat", "coast", "boat_1", ["sailboats", "boat", "boats", "sailing boat", "sailing boats"], span(22, 1, 15)],
  ["gull", "coast", "gull_1", ["gulls", "seagull", "seagulls"]],
  ["train", "alpine", "train", ["trains", "steam train", "steam trains", "locomotive", "locomotives"]],
  ["carriage", "alpine", "carriage_1", ["carriages", "train car", "train cars", "railcar", "railcars"]],
  ["viaduct", "alpine", "viaduct", ["viaducts", "stone bridge", "stone bridges"]],
  ["mountain", "alpine", "summit", ["mountains", "peak", "peaks"]],
  ["fir_tree", "alpine", "forest_0", ["fir trees", "fir", "firs", "pine tree", "pine trees"], span(60, 25, 5)],
  ["fish", "stripes", "fish_1", ["fishes", "tropical fish", "clownfish"]],
  ["tang", "reef", "fish_2", ["tangs", "yellow tang", "yellow tangs"]],
  ["starfish", "reef", "starfish", ["starfishes", "sea star", "sea stars"], span(17, 1, 16)],
  // In the reef group, a branching coral follows seagrass, a smaller coral
  // and rocks. Four sponges follow the branching coral.
  ["coral", "reef", "reef_1", ["corals", "branching coral"], span(194, 44, 62)],
  ["tube_sponge", "reef", "reef_1", ["tube sponges", "sea sponge", "sea sponges"], span(194, 106, 32)],
  ["seagrass", "reef", "reef_1", ["sea grass", "seaweed"], span(194, 0, 7)],
  ["skyscraper", "city", "tower_1", ["skyscrapers", "tower", "towers"]],
  // Water glints in the suspension group follow the deck lights.
  ["bridge", "city", "suspension", ["bridges", "suspension bridge", "suspension bridges"], keys =>
    span(176, 0, 176)(keys).filter((_, i) => i < 143 || i >= 165 || (i - 143) % 2 === 0)],
  ["hot_air_balloon", "desert", "balloon_1", ["hot air balloons", "balloon", "balloons"]],
  ["mesa", "desert", "canyon", ["mesas"], span(162, 35, 17)],
  ["cactus", "desert", "desert_edge_0", ["cacti", "cactuses", "saguaro", "saguaros"], span(92, 1, 29)],
  ["agave", "desert", "desert_edge_0", ["agaves"], span(92, 59, 7)],
  ["vase", "table", "vase", ["vases"], keys => keys.filter(k => !k.endsWith("_shadow"))],
  ["flower", "flowers", "flower_2", ["flowers", "daisy", "daisies", "blossom", "blossoms"]],
  ["bouquet", "flowers", "vase", ["bouquets", "bunch of flowers"], span(39, 2, 22)],
  ["mug", "table", "mug_1", ["mugs", "cup", "cups", "coffee mug", "coffee mugs"], keys => keys.filter(k => !k.endsWith("_shadow"))],
  ["apple", "table", "apple_1", ["apples"], keys => keys.filter(k => !k.endsWith("_shadow"))],
  ["planet", "space", "planet", ["planets", "ringed planet", "ringed planets", "saturn"]],
  ["moon", "space", "moon_1", ["moons"]],
  // Skip the long exhaust ribbons and sparks, keep engine through nose.
  ["rocket", "space", "rocket", ["rockets", "rocket ship", "rocket ships", "spaceship", "spaceships"], span(41, 26, 15)],
  ["sun", "coast", "sun", ["suns"]],
  ["star", "space", "space", ["stars"], span(166, 1, 1)],
  ["cloud", "desert", "sky", ["clouds"], span(17, 1, 2), { children: false }],
];

export function extract(scene, root, select = keys => keys, {children = true} = {}) {
  const groups = { world: { pivot: [128, 128] } };
  const surfaces = {};
  const subtree = new Set([root]);
  for (const parent of subtree) {
    if (!Object.hasOwn(scene.groups, parent)) throw Error("Missing poster group " + parent);
    if (!children) continue;
    for (const [name, group] of Object.entries(scene.groups)) {
      if (group.parent === parent) subtree.add(name);
    }
  }

  // Detached ancestors are identity in the source scenes. Refuse to discard
  // meaningful ancestor transforms or inherited patterns.
  for (let key = scene.groups[root].parent; key; key = scene.groups[key].parent) {
    const g = scene.groups[key];
    if (g.turn_deg || (g.scale ?? 1) !== 1 || g.shift?.some(Boolean) || g.pattern)
      throw Error("Cannot detach " + root + " from transformed ancestor " + key);
  }
  for (const name of subtree) groups[name] = structuredClone(scene.groups[name]);
  groups[root].parent = "world";

  const ordered = Object.entries(scene.surfaces).sort((a, b) => a[1].depth - b[1].depth);
  const local = ordered.filter(([, s]) => s.parent === root).map(([key]) => key);
  const picked = new Set(select(local));
  for (const [key, surface] of ordered) {
    if (!subtree.has(surface.parent) || (surface.parent === root && !picked.has(key))) continue;
    if (surface.shadow_from && !subtree.has(surface.shadow_from))
      throw Error("External shadow dependency on " + surface.shadow_from);
    surfaces[key] = structuredClone(surface);
  }
  if (!Object.keys(surfaces).length) throw Error("No geometry for " + root);

  const result = {units: scene.units, groups, surfaces};
  for (const obj of [...Object.values(groups), ...Object.values(surfaces)]) {
    if (!obj.pattern) continue;
    const use = typeof obj.pattern === "string" ? obj.pattern : obj.pattern.use;
    if (!Object.hasOwn(scene.patterns ?? {}, use)) throw Error("Missing pattern " + use);
    result.patterns ??= {};
    result.patterns[use] = structuredClone(scene.patterns[use]);
  }
  return result;
}

// When part of an environmental group becomes a standalone asset, give it
// its own name and pivot. Do not change source geometry, pattern phase or
// any nonidentity transform. Subgroups keep their original attachments.
const detach = new Set(["forest_0", "reef_1", "canyon", "desert_edge_0", "sky", "space"]);
function individual(scene, id, root) {
  if (!detach.has(root)) return scene;
  const g = scene.groups[root];
  const objects = Object.values(scene.surfaces);
  if (g.turn_deg || g.scale !== 1 || g.shift.some(Boolean) || g.pattern ||
      objects.some(o => o.parent !== root || o.shadow_from || o.pattern))
    throw Error("Cannot recenter " + root);
  const uv = objects.flatMap(o => o.outline);
  g.pivot = [0, 1].map(axis => {
    const values = uv.filter((_,i) => i % 2 === axis);
    return (Math.min(...values) + Math.max(...values)) / 2;
  });
  scene.groups[id] = g;
  delete scene.groups[root];
  scene.surfaces = Object.fromEntries(Object.entries(scene.surfaces).map(([name, o]) =>
    [id + name.slice(root.length), {...o, parent:id}]));
  return scene;
}

export function entries() {
  const scenes = {};
  const out = {};
  for (const [id, source, root, aliases, select, options] of recipes) {
    const prompt = sources[source];
    scenes[source] ??= build(plan(prompt, 2));
    out[id] = {
      aliases: [id.replaceAll("_"," "), ...aliases],
      source: "poster/" + source + " · seed 2 · " + prompt + " · " + root,
      scene: individual(extract(scenes[source], root, select, options), id, root),
    };
  }
  return out;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.stdout.write(JSON.stringify(entries()) + "\n");
}
