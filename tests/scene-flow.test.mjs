import assert from "node:assert/strict";
import test from "node:test";
import { plan, build } from "../docs/generator/index.mjs";
import { subjects, inspectSubject } from "../docs/mapping.mjs";
import { visibility } from "../docs/renderer.mjs";

for (const [prompt,kind,label,group,n] of [
  ["a red train with four carriages","alpine","Carriages","carriage",4],
  ["eight fish on a reef","reef","Fish","fish",8],
  ["three blue towers by a river","city","Towers","tower",3],
  ["two hot air balloons above mesas","desert","Balloons","balloon",2],
  ["a rocket and three moons","space","Moons","moon",3],
  ["a mug and two apples","table","Apples","apple",2],
  ["a vase with six daisies","table","Flowers","flower",6],
]) {
  test("prompt mapping for "+prompt,()=>{
    const spec=plan(prompt+" titled 'Moon Train' at dawn");
    assert.equal(spec.resolved.kind,kind);
    assert.deepEqual(spec.unparsed,[]);
    const scene=build(spec);
    const subject=subjects(spec,scene).find(s=>s.label===label);
    assert.equal(subject.roots.length,n);
    assert.ok(subject.roots.includes(group+"_1"));
    const part=inspectSubject(scene,subject.roots);
    assert.ok(Object.keys(part.surfaces).length>=n);
    assert.ok(Object.values(part.surfaces).every(s=>part.groups[s.parent]));
    assert.equal(scene.surfaces.heading_title.text.value,"MOON TRAIN");
    assert.deepEqual(scene,build(JSON.parse(JSON.stringify(spec))));
  });
}

test("the inspector reads the edited vase, all its flowers and no unrelated cup",()=>{
  const spec=plan("a teal vase with five yellow daisies and a red mug");
  const scene=build(spec);
  const vase=subjects(spec,scene).find(s=>s.label==="Vase");
  scene.groups.vase.shift=[9,0];
  const part=inspectSubject(scene,vase.roots);
  assert.deepEqual(part.groups.vase.shift,[9,0]);
  assert.ok(part.groups.flower_5);
  assert.ok(!part.groups.mug_1);
  assert.equal(spec.explicit.mug_color,"red");
  assert.equal(spec.explicit.flower_color,"yellow");
});

test("styles preserve titles and a control overrides an explicit style",()=>{
  const prompt="a cut-paper rocket titled 'Neon Reef'";
  assert.equal(plan(prompt).explicit.style,"paper");
  assert.equal(plan(prompt).explicit.title,"Neon Reef");
  const spec=plan(prompt,7,"ink");
  assert.equal(spec.controls.style,"ink");
  assert.equal(spec.resolved.style,"ink");
  assert.equal(plan("ink train").resolved.style,"ink");
  assert.throws(()=>plan("a neon ink rocket"),/one illustration style/);
  assert.throws(()=>plan("a train and a rocket"),/one setting/);
  for (const t of ["9 fish","six carriages","eight flowers","4 apples","three mugs","5 balloons","6 towers","4 moons"]) {
    assert.throws(()=>plan(t),/Choose|Maximum/,t);
  }
});

test("independent still-life roles and orbit positions stay visible at different seeds",()=>{
  for (const seed of [1,2,10,14,57,811]) {
    for (const [prompt,names] of [
      ["a vase with seven flowers, two cups and three apples",["flower_1","flower_7","mug_1","mug_2","apple_1","apple_3"]],
      ["a rocket and three moons",["rocket","planet","moon_1","moon_2","moon_3"]],
    ]) {
      const p=build(plan(prompt,seed));
      const owners=[null,...Object.values(p.surfaces).sort((a,b)=>a.depth-b.depth).map(s=>s.parent)];
      const {ids}=visibility(p,128);
      for (const name of names) assert.ok(ids.filter(i=>owners[i]===name).length>30,seed+" "+name);
    }
  }
  const coffee=build(plan("a coffee mug"));
  const planet=build(plan("Saturn with no moons"));
  assert.ok(!coffee.groups.vase && !coffee.groups.apple_1);
  assert.ok(!planet.groups.rocket && !planet.groups.moon_1);
});
