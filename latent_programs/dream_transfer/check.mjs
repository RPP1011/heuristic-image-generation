// Only training and synthetic control prompts are read by these checks.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {join} from "node:path";
import {withExamples} from "../../docs/generator/examples.mjs";
import {build, plan} from "../../docs/generator/index.mjs";

const [src, dir] = process.argv.slice(2);
const read = (...args) => JSON.parse(readFileSync(join(...args)));
const model = read(dir, "model.json");
const bank = read(dir, "bank.json");
const planner = withExamples(model,bank);
for (const {number,prompt} of read(dir,"training.json")) {
  const spec = planner.plan(prompt);
  assert.equal(spec.example, number);
  assert.deepEqual(spec.resolved, read(src,String(number),"plan.json").attributes);
  assert.deepEqual(planner.build(spec), read(src,String(number),"scene.json"));
}
const generate = text => planner.build(planner.plan(text));
const plain = generate("portrait");
const blue = generate("portrait with a blue sweater");
assert.deepEqual(plain.groups, blue.groups);
let changed = 0;
for (const [key, s] of Object.entries(blue.surfaces)) {
  const base = plain.surfaces[key];
  if (s.parent === "sweater") {
    assert.deepEqual({...s, tone:base.tone}, base);
    if (String(s.tone.base) !== String(base.tone.base)) changed++;
  } else assert.deepEqual(s,base);
}
assert.ok(changed > 0);
assert.deepEqual(plain, generate("portrait"));
assert.ok(!plain.groups.spectacles && generate("portrait with glasses").groups.spectacles);
assert.ok(!generate("teacup").groups.steam && generate("steaming teacup").groups.steam);
assert.equal(generate("mug with the word 'COAST'").surfaces.inscription_print.text.value, "COAST");
assert.deepEqual(generate("a lighthouse"), build(plan("a lighthouse", model.seed)));
assert.throws(() => generate("flibbertigibbet"));
assert.throws(() => planner.plan("teacup", 98), /seed/);
console.log("All six archived plans and every scene record reproduced. Synthetic controls passed.",changed,"local tone changes.");
