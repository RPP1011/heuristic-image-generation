import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {vocabulary} from "../docs/generator/vocabulary.mjs";
import {render} from "../docs/renderer.mjs";
import {predictRelation} from "../docs/generator/refinement.mjs";

const data=JSON.parse(readFileSync(new URL("../docs/vocabulary.json",import.meta.url)));
const lib=vocabulary(data);

test("manual environment, concurrent depth and a bound panel edit",async()=>{
  const z={vocabulary:data.version,environment:{base:[20,40,60],regions:[
    {box:[25,35,91,93],rim:[5,10,20,30],base:[230,255,240]},
    {parent:0,box:[40,50,60,70],base:[40,70,230]}]},instances:[]};
  const before=await render(lib.expand(z),256);
  z.environment.regions[0].shift=[128,0];
  const after=await render(lib.expand(z),256);
  const pixel=(im,x,y)=>Array.from(im.bytes.slice((256*y+x)*4,(256*y+x)*4+3));
  for(const x of [21,32,55]) assert.deepEqual(pixel(before,x,60),pixel(after,x+128,60));
  assert.deepEqual(pixel(after,55,60),[20,40,60]);
  z.environment.regions[1].parent=1;
  assert.throws(()=>lib.expand(z),/parent/);
});

test("setting prompts supply editable defaults without requiring a primary subject",async()=>{
  for(const prompt of ["an office","a bedroom","a kitchen"]) {
    const p=lib.plan(prompt);
    assert.ok(p.defaults.setting.subjects.length>=2);
    assert.deepEqual(p.explicit.subjects,[]);
    assert.deepEqual(p,lib.plan(prompt));
    assert.ok(p.latent.instances.every(r=>r.footprint));
    const scene=lib.build(p);
    assert.ok(scene.surfaces["environment.0"].light.shade0);
    const im=await render(scene,96);
    assert.ok(im.bytes.length===96*96*4);
  }
  const p=lib.plan("an apple in a kitchen");
  assert.equal(p.latent.instances.length,1);
  assert.ok(p.latent.environment);
  assert.equal(lib.plan("an apple on a blue background").latent.environment,undefined);
});

test("proposal trace, order, sizes, placement and named joint edits",()=>{
  const p=lib.plan("a small apple in front of a large mug");
  const [back,front]=p.latent.instances;
  assert.equal(back.concept,"mug");
  assert.ok(front.size<back.size);
  const steps=p.refinement.steps.slice(1);
  assert.ok(steps.length>2);
  for(let i=1;i<steps.length;i++) assert.ok(steps[i].loss<=steps[i-1].loss);
  assert.ok(steps.at(-1).loss<steps[0].loss);
  for(const [rel,axis,sign] of [["right of",0,1],["left of",0,-1],["below",1,1],["above",1,-1]]) {
    const [a,b]=lib.plan("a bird "+rel+" a zebra").latent.instances;
    assert.ok((a.position[axis]-b.position[axis])*sign>0);
  }
  const c=lib.plan("a cat looking up beside a lamp").latent.instances[0];
  assert.ok(c.joints.head.turn_deg>0);
  const pair=lib.plan("two red pandas facing each other").latent.instances;
  assert.notEqual(pair[0].mirror,pair[1].mirror);
  const f=lib.plan("an apple behind a mug");
  assert.equal(f.latent.instances[0].concept,"apple");
  assert.equal(lib.plan("a dog on a bed",2,"single").refinement.steps.length,2);
  assert.equal(lib.plan("a dog on a bed",2,"baseline").refinement,undefined);
  assert.throws(()=>lib.plan("a dog",2,"missing"),/mode/);
});

test("frozen relation prior includes both nouns and bridge words",()=>{
  const p=predictRelation("dog","bed","sitting on");
  for(const k of ["prior","first dog","second bed","token on"]) assert.ok(p.keys.includes(k));
  assert.ok(p.mean.every(Number.isFinite));
});

test("a geometry-only latent rejects detail and uses shared repeat and panel primitives",async()=>{
  const z={vocabulary:data.version,instances:[],structure:{split:156,
    panels:[{position:[72,96],size:[64,36]}],
    repeats:[{axis:"horizontal",origin:[120,52],spacing:28,count:4,length:92}]}};
  const p=lib.expand(z);
  assert.equal(Object.keys(p.surfaces).length,8);
  const rgb=await render(p,128);
  z.structure.repeats[0].count=3;
  assert.notDeepEqual((await render(lib.expand(z),128)).bytes,rgb.bytes);
  assert.throws(()=>lib.expand({...z,background:[0,0,0]}),/structural/);
  z.structure.panels[0].size[1]=34.013;
  assert.throws(()=>lib.expand(z),/structural/);
});
