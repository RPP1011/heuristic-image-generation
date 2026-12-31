import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { build, plan } from "../docs/generator/index.mjs";

function fixture(name) {
  return JSON.parse(readFileSync(new URL("../latent_programs/run/postcard/" + name, import.meta.url)));
}

for (const name of ["lumen", "alternate", "bay"]) {
  test(name + " reproduces the Python plan and every scene surface", () => {
    const expected = fixture(name + ".plan.json");
    const actual = plan(expected.prompt, expected.seed);
    assert.deepEqual(actual, expected);
    const scene = build(actual);
    assert.deepEqual(scene, fixture(name + ".scene.json"));
    assert.deepEqual(build(JSON.parse(JSON.stringify(actual))), scene);
  });
}

test("quoted title is independent of the setting and remainder", () => {
  const p = plan("A poster titled ‘Night Lighthouse’ with a cottage and a dragon");
  assert.deepEqual(p.explicit, { title: "Night Lighthouse", landmark: "cottage" });
  assert.deepEqual(p.unparsed, ["dragon"]);
  assert.equal(p.resolved.time, "sunset");
  assert.equal(build(p).surfaces.heading_title.text.value, "NIGHT LIGHTHOUSE");
});

test("ambiguous subjects, limits, contradictory locations and invalid seeds are rejected", () => {
  for (const [prompt, message] of [
    ["Three cars", /Name a lighthouse/],
    ["Four boats", /Maximum 3 boats/],
    ["6 gulls", /Maximum 5 gulls/],
    ["Two cottages", /One lighthouse or cottage/],
    ["A lighthouse and a cottage", /one phrase/],
    ["A lighthouse at noon and sunset", /one time/],
    ["A lighthouse on the left with a sailboat on the left", /open water/],
    ['A lighthouse called "A" titled "B"', /one quoted title/],
  ]) assert.throws(() => plan(prompt), message);
  for (const seed of [1.25, NaN, Infinity, 2 ** 53]) {
    assert.throws(() => plan("a lighthouse", seed), /seed/);
  }
});

test("a color edit changes just the six band materials", () => {
  const { prompt } = fixture("lumen.plan.json");
  const red = build(plan(prompt));
  const blue = build(plan(prompt.replace("red-striped", "blue-striped")));
  assert.deepEqual(red.groups, blue.groups);
  const changed = [];
  for (const [key, { tone, ...surface }] of Object.entries(red.surfaces)) {
    const { tone: other, ...corresponding } = blue.surfaces[key];
    assert.deepEqual(surface, corresponding);
    if (JSON.stringify(tone) !== JSON.stringify(other)) changed.push(key);
  }
  assert.deepEqual(changed, [
    "lighthouse_band_2", "lighthouse_005", "lighthouse_006",
    "lighthouse_band_4", "lighthouse_011", "lighthouse_012",
  ]);
});

test("seeds change geometry, bird edits preserve unrelated samples", () => {
  const prompt = "Morning with a teal cottage on the left, three yellow sailboats and 5 white birds";
  const spec = plan(prompt, -11);
  assert.equal(spec.resolved.time, "dawn");
  assert.equal(spec.geometry.boats.length, 3);
  assert.ok(spec.geometry.boats.every(([x]) => x > 128));
  assert.notDeepEqual(spec.geometry, plan(prompt, 17).geometry);
  const a = build(spec);
  const b = build(plan(prompt.replace("5 white birds", "no birds"), -11));
  assert.equal(Object.keys(a.groups).filter(k => k.startsWith("gull_")).length, 5);
  assert.equal(b.groups.gull_1, undefined);
  assert.ok(!a.groups.heading);
  for (const [key, surface] of Object.entries(a.surfaces)) {
    if (!["near_bank", "paper"].includes(surface.parent) && !surface.parent.startsWith("gull_")) {
      assert.deepEqual(surface, b.surfaces[key]);
    }
  }
});
