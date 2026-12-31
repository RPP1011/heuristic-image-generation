import assert from "node:assert/strict";
import test from "node:test";
import { build, plan } from "../docs/generator/index.mjs";
import { cutPaper } from "../docs/generator/paper.mjs";
import { render, visibility } from "../docs/renderer.mjs";

test("cut paper retains all named parts, controls and silhouettes across the seven settings", () => {
  for (const prompt of ["a rocket", "a still life", "a train", "a reef", "a lighthouse", "city", "desert"]) {
    const original = build(plan(prompt + " titled 'Bright sky'", 13));
    const styled = cutPaper(structuredClone(original));
    assert.deepEqual(styled.groups, original.groups);
    const surfaces = Object.values(styled.surfaces);
    assert.equal(new Set(surfaces.map(o => o.depth)).size, surfaces.length);
    assert.ok(new Set(surfaces.map(o => o.tone.base.join())).size <= 15);
    for (const [key, source] of Object.entries(original.surfaces)) {
      const cut = styled.surfaces[key];
      assert.equal(cut.parent, source.parent);
      assert.equal(cut.depth, source.depth);
      assert.deepEqual(cut.outline, source.outline);
      assert.equal(cut.tilt, false);
      assert.ok(cut.grain[0] > 0);
    }
    const {heading_title: type, heading_title_label: label} = styled.surfaces;
    assert.deepEqual(type.text, original.surfaces.heading_title.text);
    assert.equal(label.parent, type.parent);
    assert.ok(label.depth < type.depth);
    assert.ok(label.tone.base.every((v,i) => v - type.tone.base[i] > 150));
    // Node has no glyph rasterizer. Check the label and every other surface.
    delete styled.surfaces.heading_title;
    visibility(styled, 96);
  }
});

test("a folded apple and its backing follow one group on replay, leaving the other apple untouched", async () => {
  const original = build(plan("two red apples", 7));
  const scene = cutPaper(original);
  const {apple_1_skin: fruit, apple_1_skin_under: shade, apple_1_skin_fold: flap} = scene.surfaces;
  assert.ok(shade.depth < fruit.depth && fruit.depth < flap.depth);
  assert.equal(fruit.parent, shade.parent);
  assert.equal(fruit.parent, flap.parent);
  assert.notDeepEqual(fruit.outline, shade.outline);
  assert.notDeepEqual(fruit.tone.base, flap.tone.base);
  const replay = JSON.parse(JSON.stringify(scene));
  const a = await render(scene, 128);
  assert.deepEqual(a.bytes, (await render(replay, 128)).bytes);
  assert.notDeepEqual(a.bytes, (await render(original, 128)).bytes);
  replay.groups.apple_1.shift = [-24,-20];
  const b = await render(replay, 128);
  assert.notDeepEqual(a.bytes,b.bytes);
  // At 128 pixels the visibility grid has exactly one sample per scene unit.
  // Every visible sample of the backing and face must translate by 24 columns and 20 rows.
  const old = visibility(scene, 128).ids, moved = visibility(replay, 128).ids;
  const parts = [null, ...Object.values(scene.surfaces).sort((a,b) => a.depth-b.depth)];
  const at = surface => parts.indexOf(surface);
  for (const layer of [fruit, shade, flap]) {
    const id = at(layer);
    assert.ok(old.includes(id));
    for (const [i, owner] of old.entries()) {
      if (owner === id) assert.equal(moved[i-20*256-24], id);
    }
  }
  const fixed = at(scene.surfaces.apple_2_skin);
  assert.ok(old.includes(fixed));
  for (const [i,owner] of old.entries()) {
    if (owner === fixed) assert.equal(moved[i], fixed);
  }
});

test("fine stars and bubbles do not acquire their own cast shadows", () => {
  for (const [prompt, parent] of [["a rocket in space","space"], ["fish","bubbles"]]) {
    const p = cutPaper(build(plan(prompt, 3)));
    const keys = Object.keys(p.surfaces).filter(key => p.surfaces[key].parent === parent);
    assert.ok(keys.length > 5);
    assert.equal(keys.some(key => key.endsWith("_under")), false);
  }
});
