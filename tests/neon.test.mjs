import assert from "node:assert/strict";
import test from "node:test";
import { build, plan } from "../docs/generator/index.mjs";
import { neon } from "../docs/generator/neon.mjs";
import { Part, scene } from "../docs/generator/draw.mjs";
import { render, visibility } from "../docs/renderer.mjs";

test("neon retains geometry, readable titles and editable parent groups across settings", () => {
  for (const prompt of ["a lighthouse", "a train", "city", "reef", "desert", "rocket", "a still life"]) {
    const original = build(plan(prompt + " titled 'Lights'"));
    const styled = neon(structuredClone(original));
    assert.deepEqual(styled.groups, original.groups);
    assert.deepEqual(styled.surfaces.heading_title.text, original.surfaces.heading_title.text);
    assert.ok(styled.surfaces.heading_title.tone.base.every(c => c >= 220));
    const depths = new Set();
    let rims = 0;
    for (const [key, surface] of Object.entries(styled.surfaces)) {
      depths.add(surface.depth);
      if (original.surfaces[key]) {
        assert.deepEqual(surface.outline, original.surfaces[key].outline);
      } else {
        const source = styled.surfaces[key.replace(/_(neon|halo)$/, "")];
        assert.equal(surface.parent, source.parent);
        assert.ok(surface.depth < source.depth);
        rims++;
      }
    }
    assert.ok(rims > 0);
    assert.equal(depths.size, Object.keys(styled.surfaces).length);
    delete styled.surfaces.heading_title; // Text coverage requires the browser's font engine.
    visibility(styled, 96);
  }
});

test("neon contours expand mirrored panels and move with them after JSON replay", async () => {
  const p = scene();
  new Part(p, "background").rect(0, 0, 256, 256, "201442");
  for (const mirror of [false, true]) {
    new Part(p, mirror ? "right" : "left", [mirror ? 192 : 64, 128], 1, mirror)
      .rect(-16, -20, 16, 20, "dd2444", {name:"panel"});
  }
  const styled = neon(p);
  const replay = JSON.parse(JSON.stringify(styled));
  const before = await render(styled, 128);
  assert.deepEqual((await render(replay, 128)).bytes, before.bytes);
  assert.ok(Math.min(...styled.surfaces.left_panel_neon.outline) < 48);
  assert.ok(Math.max(...styled.surfaces.right_panel_neon.outline) > 208);
  replay.groups.right.shift = [0, 64];
  const after = await render(replay, 128);
  let changed = 0;
  for (let i = 0; i < before.bytes.length; i++) {
    if (after.bytes[i] === before.bytes[i]) continue;
    assert.ok(i % (128 * 4) >= 64 * 4, "moving the right panel must leave the left half alone");
    changed++;
  }
  assert.ok(changed > 0);
});
