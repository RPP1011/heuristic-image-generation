import assert from "node:assert/strict";
import test from "node:test";
import {build,plan} from "../docs/generator/index.mjs";
import {subjects,inspectSubject} from "../docs/mapping.mjs";
import {patternFor,stripeCoverage} from "../docs/patterns.mjs";
import {render,visibility} from "../docs/renderer.mjs";

const paint = [200,50,20], base = [40,40,40], white = [255,255,255];
const rect = (parent,depth,x,y,r,b,color=base) => ({
  parent,depth,outline:[x,y,r,y,r,b,x,b],tilt:false,tone:{base:color},
});
const rgb = (bytes,x,y) => [...bytes.slice((256*y+x)*4,(256*y+x)*4+3)];
async function pixels(scene) {return (await render(scene,256)).bytes;}

// Bypass the text planner to exercise the operator directly.
function splitPanel() {
  return {
    patterns:{fabric:{type:"stripes",pitch:16,color:paint}},
    groups:{
      root:{pivot:[0,0]}, panel:{parent:"root",pivot:[128,128],pattern:"fabric"},
      flap:{parent:"panel",pivot:[140,135]},
    },
    surfaces:{
      sheet:rect("root",1,-1,-1,257,257,white),
      left:rect("panel",2,96,96,128,160),
      right:rect("flap",3,128,96,160,160),
      cover:rect("root",4,115,110,148,117,white),
    },
  };
}

test("one inherited pattern crosses a joint and follows edits in rest coordinates",async()=>{
  const scene = splitPanel();
  const a = await pixels(scene);
  assert.deepEqual(rgb(a,111,128),paint);
  assert.deepEqual(rgb(a,142,128),paint);
  assert.deepEqual(rgb(a,142,135),base);
  assert.deepEqual(rgb(a,142,112),white);
  const whole = splitPanel();
  delete whole.surfaces.right;
  whole.surfaces.left = rect("panel",2,96,96,160,160);
  assert.deepEqual(a, await pixels(whole));
  scene.groups.flap.shift = [0,7];
  const b = await pixels(scene);
  assert.deepEqual(rgb(b,142,135),paint);
  assert.deepEqual(rgb(b,142,128),base);
  scene.groups.panel.turn_deg = 90;
  scene.groups.panel.scale = 2;
  const c = await pixels(scene);
  assert.deepEqual(rgb(c,142,99),paint);
  assert.deepEqual(rgb(c,128,99),base);
});

test("shared edits reach both bindings, preserving visibility and unrelated pixels",async()=>{
  const scene = splitPanel();
  const {ids} = visibility(scene,256);
  const a = await pixels(scene);
  scene.surfaces.right.pattern = {use:"fabric",phase:.5};
  scene.patterns.fabric.color = [2,80,210];
  const b = await pixels(scene);
  assert.deepEqual(ids,visibility(scene,256).ids);
  assert.deepEqual(rgb(b,111,128),[2,80,210]);
  assert.deepEqual(rgb(b,142,143),[2,80,210]);
  assert.deepEqual(rgb(b,142,135),base);
  const before = new Uint32Array(a.buffer), after = new Uint32Array(b.buffer);
  for (let i=0; i<256*256; i++) {
    if (before[i]===after[i]) continue;
    const j = 4*256*Math.floor(i/256)+2*(i%256);
    assert.ok([0,1,512,513].some(k=>ids[j+k]===2 || ids[j+k]===3));
  }
  scene.surfaces.right.pattern = null;
  const c = await pixels(scene);
  assert.deepEqual(rgb(c,142,135),base);
  assert.deepEqual(rgb(c,142,128),base);
});

test("narrow bands average to duty and invalid pattern edits are rejected",()=>{
  const scene = splitPanel();
  scene.patterns.fabric.pitch = .001;
  scene.patterns.fabric.duty = .36;
  const pattern = patternFor(scene,scene.surfaces.right,.5);
  assert.ok(Math.abs(stripeCoverage(pattern,138.03,150.7)-.36)<1e-9);
  for (const change of [{pitch:0},{color:[10,40]},{duty:1},{angle:"90"},{type:"other"}]) {
    const bad = splitPanel();
    Object.assign(bad.patterns.fabric,change);
    assert.throws(()=>visibility(bad,256),/stripes/);
  }
  for (const bad of ["missing","constructor",{use:"fabric",duty:.2}]) {
    scene.groups.panel.pattern=bad;
    assert.throws(()=>visibility(scene,256),/pattern/);
  }
});

test("text attaches one definition to enamel and glaze and exposes it in Prompt → JSON",()=>{
  const spec = plan("a striped blue vase and two red-striped mugs with an apple",2);
  const scene = build(spec);
  assert.deepEqual(spec.unparsed,[]);
  assert.deepEqual(Object.keys(scene.patterns),["ivory"]);
  assert.deepEqual(Object.keys(scene.surfaces).filter(k=>scene.surfaces[k].pattern),
    ["vase_glaze","mug_1_enamel","mug_2_enamel"]);
  const rows = subjects(spec,scene);
  const mugs = rows.find(r=>r.label==="Coffee");
  assert.equal(mugs.explicit.mug_striped,true);
  assert.deepEqual(inspectSubject(scene,mugs.roots).patterns,scene.patterns);
  assert.equal(inspectSubject(scene,["apple_1"]).patterns,undefined);
  assert.deepEqual(plan("striped train").unparsed,["striped"]);
  assert.equal(build(plan("a red mug")).patterns,undefined);
});

test("same operator on skins, fish and rockets across styles",()=>{
  for (const [noun,count] of [["a striped apple",1],["three striped tropical fish",3],["a striped rocket",1]]) {
    for (const style of ["", "cut paper", "ink", "neon"]) {
      const scene=build(plan(style+" "+noun,2));
      const striped = Object.values(scene.surfaces).filter(o=>o.pattern);
      assert.equal(striped.length,count,style+" "+noun);
      for (const o of striped) assert.equal(scene.patterns[o.pattern.use].type,"stripes");
      visibility(scene,128);
    }
  }
});
