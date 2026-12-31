import assert from "node:assert/strict";
import test from "node:test";
import { buildWorld } from "../docs/generator/worlds.mjs";
import { render, visibility } from "../docs/renderer.mjs";

// Check the generated surface ownership grid. Merely counting the groups
// would miss a hidden balloon, an off-frame carriage or an occluded fish.
function bounds(p, size = 96) {
  const { ids } = visibility(p, size);
  const keys = [null, ...Object.values(p.surfaces).sort((a,b) => a.depth-b.depth).map(s => s.parent)];
  const frame = 2*size, result = new Map();
  for (const [i, id] of ids.entries()) {
    const key = keys[id];
    if (!result.has(key)) result.set(key, { samples:0, x:0, top:frame });
    const box = result.get(key);
    box.samples++;
    box.x += i%frame;
    box.top = Math.min(box.top, Math.floor(i/frame));
  }
  for (const box of result.values()) {
    box.x *= 256/(frame*box.samples);
    box.top *= 256/frame;
  }
  return result;
}

const families = [
  ["alpine","carriage",5,"locomotive"],
  ["reef","fish",8,"fish_1"],
  ["city","tower",4,"tower_1"],
  ["desert","balloon",4,"balloon_1"],
];

for (const [kind,noun,max,leader] of families) {
  const params = { kind, time:"day", title:"", count:2, side:"right", color:"red" };
  const make = (seed, patch = {}) => buildWorld({seed, resolved:{...params,...patch}});

  test(kind + " retains the requested visible count, side and space for the title", () => {
    for (const [i,time] of ["day","sunset","dawn","night"].entries()) {
      const count = [1,max,2,max][i], side = i<2 ? "left" : "right";
      const p = make([3,24,17,2][i], {count,side,time,title:"Example",color:null});
      const boxes = bounds(p);
      const subjects = [...boxes].filter(([name]) => name.startsWith(noun+"_"));
      assert.equal(subjects.length,count);
      for (const [name,b] of subjects) {
        assert.ok(b.samples>30, name + " needs a visible silhouette");
        assert.ok(b.top>47, name + " overlaps the title");
      }
      const focus = boxes.get(leader);
      assert.ok(side==="left" ? focus.x<128 : focus.x>128, "main subject side");
    }
  });

  test(kind + " is repeatable, responds to seed and changes color without moving surfaces", async () => {
    const p = make(2);
    assert.deepEqual(make(2),p);
    const raw = await render(p,80);
    const variant = await render(make(19),80);
    assert.notDeepEqual(raw.bytes,variant.bytes);
    const blue = make(2,{color:"blue"});
    assert.deepEqual(blue.groups,p.groups);
    const before = visibility(p,80).ids, after = visibility(blue,80).ids;
    assert.deepEqual(before,after);
    const painted = await render(blue,80);
    const parents = [null, ...Object.values(p.surfaces).map(s => s.parent)];
    // City lights also tint the corresponding water reflections.
    const allowed = key => key.startsWith(noun+"_") || key===leader ||
      (kind==="city" && key==="river");
    for (const [key,surface] of Object.entries(p.surfaces)) {
      if (!allowed(surface.parent)) assert.deepEqual(surface,blue.surfaces[key]);
    }
    let leaderPixels = 0;
    for (let px=0;px<80*80;px++) {
      if ([0,1,2].some(i=>raw.bytes[4*px+i] !== painted.bytes[4*px+i])) {
        const sample = Math.floor(px/80)*320 + px%80*2;
        // A boundary pixel can mix two unrelated surface IDs. At least
        // one of its four samples must belong to a recolorable group.
        const owners = [0,1,160,161].map(offset => parents[before[sample+offset]]);
        assert.ok(owners.some(allowed));
        if (owners.every(key=>key===leader)) leaderPixels++;
      }
    }
    assert.ok(leaderPixels > 0, "the leader should be repainted");
  });
}
