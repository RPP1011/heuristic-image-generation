import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { withExamples } from "../docs/generator/examples.mjs";
import * as base from "../docs/generator/index.mjs";

const read = name => JSON.parse(readFileSync(
  new URL("../latent_programs/run/dream_transfer/" + name, import.meta.url)));
const model = read("fit/model.json");
const bank = read("fit/bank.json");
const engine = withExamples(model,bank);
const draw = prompt => engine.build(JSON.parse(JSON.stringify(engine.plan(prompt))));

test("the transfer planner uses six distinct examples with disjoint prompt indices", () => {
  const rows = read("fit/training.json");
  const indices = new Set(rows.map(row => row.index));
  assert.equal(indices.size,6);
  assert.equal(read("test/results.json").length,8);
  for (const row of read("test/results.json")) assert.ok(!indices.has(row.index));
  for (const row of rows) {
    const p = engine.plan(row.prompt);
    assert.equal(p.example, row.number);
    assert.deepEqual(p.resolved,model.records.find(r => r.number===row.number).observed);
  }
});

test("all configurations expand to complete, independently editable scenes", () => {
  const ids = new Set();
  for (const row of model.records) for (const item of row.variants) {
    const spec = {source:"examples",example:row.number,program:item.program,resolved:item.controls,edits:[]};
    const p = engine.build(spec);
    ids.add(item.program);
    for (const [i,s] of Object.values(p.surfaces).entries()) {
      assert.ok(p.groups[s.parent]);
      assert.equal(s.depth,i+1);
      if (s.grain) assert.equal(s.grain.length,5);
    }
  }
  assert.equal(ids.size,bank.programs.length);
  assert.equal(ids.size,30);
  const original = draw("a mug");
  const changed = draw("a mug");
  Object.values(changed.surfaces)[0].tone.base[0] = -500;
  changed.groups.world.pivot[0] = -500;
  assert.deepEqual(draw("a mug"),original);
});

test("the same plan can be expanded with and without the learned palette", () => {
  const prompt = "portrait with blue hair and glasses";
  const spec = engine.plan(prompt);
  const raw = engine.build(engine.plan(prompt,2024,{material:false}));
  assert.equal(spec.edits[0].group,"hair");
  assert.equal(spec.edits[0].distance,0);
  const changed = engine.build(spec);
  assert.deepEqual(changed.groups,raw.groups);
  assert.ok(changed.groups.spectacles);
  let count = 0;
  for (const [key,s] of Object.entries(changed.surfaces)) {
    if (s.parent === "hair") {
      if (String(raw.surfaces[key].tone.base) !== String(s.tone.base)) count++;
      s.tone.base = raw.surfaces[key].tone.base;
    }
  }
  assert.ok(count);
  assert.deepEqual(changed,raw);
});

test("unseen lettering stays literal and unsupported commands retain browser behavior", () => {
  const text = "a mug with the word 'Lake'";
  assert.equal(draw(text).surfaces.inscription_print.text.value, "Lake");
  assert.throws(()=>engine.plan("portrait",2025),/seed/);
  assert.throws(()=>engine.plan("flibbertigibbet"));
  const prompt="a night lighthouse";
  assert.deepEqual(draw(prompt),base.build(base.plan(prompt,model.seed)));
});
