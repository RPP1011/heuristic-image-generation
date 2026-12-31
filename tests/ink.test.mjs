import assert from "node:assert/strict";
import test from "node:test";
import { build, plan } from "../docs/generator/index.mjs";
import { Part, scene } from "../docs/generator/draw.mjs";
import { ink } from "../docs/generator/ink.mjs";
import { render, visibility } from "../docs/renderer.mjs";

test("ink retains titles, geometry and every surface owner across all settings", () => {
  for (const subject of ["alpine train","reef","night city","lighthouse","still life","rocket","balloons"]) {
    const spec = plan(subject + " titled 'Morning Star'",2);
    const base = build(spec);
    spec.resolved.style = "ink";
    const styled = build(spec);
    assert.deepEqual(styled.groups,base.groups);
    assert.deepEqual(Object.keys(styled.surfaces),Object.keys(base.surfaces));
    for (const [name,s] of Object.entries(styled.surfaces)) {
      const old = base.surfaces[name];
      assert.deepEqual(s.outline,old.outline);
      assert.equal(s.depth,old.depth);
      assert.equal(s.parent,old.parent);
      assert.equal(s.smooth,old.smooth);
    }
    const title = styled.surfaces.heading_title;
    assert.deepEqual(title.text,base.surfaces.heading_title.text);
    assert.equal(title.hatch,undefined);
    assert.ok(Object.values(styled.surfaces).some(s=>s.hatch));
    // Text coverage requires the browser's font engine.
    delete styled.surfaces.heading_title;
    delete base.surfaces.heading_title;
    assert.deepEqual(visibility(styled,96).ids,visibility(base,96).ids);
  }
});

function panel() {
  const p = scene();
  new Part(p,"paper").rect(-1,-1,257,257,"ffffef");
  new Part(p,"tile",[64,128]).rect(-46,-46,46,46,"808080",{name:"face"});
  return ink(p);
}

test("engraved marks replay from JSON and follow moved geometry in local coordinates",async()=>{
  const p = panel();
  const original = await render(p,256);
  const replay = JSON.parse(JSON.stringify(p));
  assert.deepEqual((await render(replay,256)).bytes,original.bytes);
  replay.groups.tile.shift = [128,0];
  const moved = await render(replay,256);
  let lo=255, hi=0;
  for (let y=90;y<160;y++) {
    for (let x=25;x<102;x++) {
      const i=4*(y*256+x);
      lo=Math.min(lo,original.bytes[i]);
      hi=Math.max(hi,original.bytes[i]);
      assert.equal(moved.bytes[i+128*4],original.bytes[i]);
    }
  }
  assert.ok(hi-lo>105,"a uniform midtone should contain distinct grooves");
});

test("changing one hatch stays inside its surface, malformed pitch is rejected",async()=>{
  const p = panel();
  const a = await render(p,128);
  p.surfaces.tile_face.hatch.angle += 37;
  const b = await render(p,128);
  let changed=0;
  for (let i=0; i<a.bytes.length; i+=4) {
    if (a.bytes[i]===b.bytes[i]) continue;
    const x=(i/4)%128, y=Math.floor(i/512);
    assert.ok(x>=8 && x<=55 && y>=40 && y<=88);
    changed++;
  }
  assert.ok(changed>100);
  p.surfaces.tile_face.hatch.pitch = 0;
  assert.throws(()=>visibility(p,128),/hatch material/);
});
