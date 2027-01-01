// Test image fidelity at source coordinates before normalizing library entries.
import assert from "node:assert/strict";
import test from "node:test";
import { build, plan } from "../../docs/generator/index.mjs";
import { render, visibility } from "../../docs/renderer.mjs";
import { entries, extract } from "./build.mjs";

const library = entries();

test("all references resolve locally, with one root below world and no alias conflicts", () => {
  const aliases = new Set();
  assert.equal(Object.keys(library).length, 32);
  for (const [id, {aliases: names, scene: p}] of Object.entries(library)) {
    assert.deepEqual(p.groups.world, {pivot: [128,128]});
    assert(names.includes(id.replaceAll("_", " ")));
    for (const name of names) {
      assert(!aliases.has(name), name);
      aliases.add(name);
    }
    assert.equal(Object.values(p.groups).filter(g => g.parent === "world").length, 1);
    for (const o of Object.values(p.surfaces)) {
      assert.notEqual(o.parent, "world");
      if (o.shadow_from) assert(Object.hasOwn(p.groups, o.shadow_from));
      const seen = new Set();
      let key = o.parent;
      while (key !== "world") {
        assert(!seen.has(key), id);
        seen.add(key);
        key = p.groups[key].parent;
      }
    }
  }
  assert.deepEqual(Object.keys(library.cloud.scene.groups), ["world","cloud"]);
  assert.equal(library.lighthouse.scene.groups.lantern.parent, "lighthouse");
  assert.equal(library.train.scene.groups.steam.parent, "locomotive");
  assert.equal(library.train.scene.groups.locomotive.parent, "train");
  assert.equal(library.bouquet.scene.groups.flower_2.parent, "vase");
  assert(!library.bouquet.scene.surfaces.vase_glaze);
});

test("subjects do not inherit unrelated patterns, shadows, or transformed parents", () => {
  const p = build(plan("A striped blue vase with a striped white mug", 2));
  const mug = extract(p, "mug_1");
  assert.deepEqual(Object.keys(mug.patterns), ["navy"]);
  mug.patterns.navy.color[0] = 91;
  assert.notEqual(p.patterns.navy.color[0], 91);
  p.surfaces.mug_1_enamel.shadow_from = "vase";
  assert.throws(() => extract(p, "mug_1"), /External shadow/);
  p.groups.world.shift = [5, 0];
  assert.throws(() => extract(p, "vase"), /transformed ancestor/);
});

const size = 256;
async function observe(p) {
  const {ids} = visibility(p, size);
  const depth = [null, ...Object.values(p.surfaces).map(o => o.depth).sort((a,b) => a-b)];
  return {depths: ids.map(id => depth[id]), rgb: (await render(p, size)).bytes};
}

test("fully visible source pixels match independent browser renders", async t => {
  const originals = new Map();
  let total = 0;
  for (const [id, {source, scene}] of Object.entries(library)) {
    const prompt = source.split(" · ")[2];
    if (!originals.has(prompt)) originals.set(prompt, await observe(build(plan(prompt, 2))));
    const full = originals.get(prompt);

    const p = structuredClone(scene);
    p.surfaces.paper = {
      parent:"world", depth:0, outline:[-1,-1,257,-1,257,257,-1,257], tilt:false,
      tone:{base:[83,99,113]},
    };
    const own = await observe(p);
    let seen = 0;
    for (let pos = 0; pos < size*size; pos++) {
      const i = 2*(pos%size) + 4*size*Math.floor(pos/size);
      if (![i,i+1,i+size*2,i+size*2+1].every(j => own.depths[j] && own.depths[j] === full.depths[j])) continue;
      for (let ch = 0; ch < 3; ch++) assert.equal(own.rgb[4*pos+ch], full.rgb[4*pos+ch], id);
      seen++;
    }
    assert(seen > 0, id);
    total += seen;
  }
  t.diagnostic(total + " pixels fully covered by the extracted geometry in both contexts");
});
