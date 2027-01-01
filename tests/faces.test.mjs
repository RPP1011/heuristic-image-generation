import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { vocabulary } from "../docs/generator/vocabulary.mjs";
import { resolveEntity } from "../docs/generator/entities.mjs";

const data=JSON.parse(readFileSync(new URL("../docs/vocabulary.json",import.meta.url)));
const lib=vocabulary(data);
const manual={vocabulary:data.version,instances:[],structure:{
  view:[256,192],cuts:[[1,16,12],[2,8,16]],faces:[{cell:4},{cell:5},{cell:3}]}};

test("manual surface program, local translation and parent cut edits",()=>{
  const {entities,scene}=lib.describe(manual);
  const roots=entities.map(e=>e.roots[0]);
  const outlines=s=>roots.map(key=>s.surfaces[key].outline);
  assert.equal(resolveEntity(entities,"cell 5").id,"face_2");
  assert.deepEqual(entities[0].path,["structure","faces",0]);
  const [top,bottom,right]=outlines(scene);
  assert.equal(Math.max(...top.filter((_,i)=>i%2===0)),96);
  assert.equal(Math.min(...bottom.filter((_,i)=>i%2)),128);
  const moved=lib.expand(lib.edit(manual,"surface 2",{move:[-12,4]}));
  const expected=structuredClone(scene);
  expected.groups[roots[1]].shift=[-12,4];
  assert.deepEqual(moved,expected);
  const child=structuredClone(manual);
  child.structure.cuts[1][2]=22;
  const after=outlines(lib.expand(child));
  assert.notDeepEqual(after[0],top);
  assert.notDeepEqual(after[1],bottom);
  assert.deepEqual(after[2],right);
  const parent=structuredClone(manual);
  parent.structure.cuts[0][2]=18;
  const shifted=outlines(lib.expand(parent));
  for(const [i,before] of [top,bottom,right].entries()) assert.notDeepEqual(shifted[i],before);
  const reversed=structuredClone(manual);
  reversed.structure.cuts[0][1]=0;
  const inverse=lib.expand(reversed);
  assert.deepEqual(outlines(inverse),outlines(scene));
  assert.notDeepEqual(inverse.surfaces[roots[2]].tone,scene.surfaces[roots[2]].tone);
});

test("closed partition grammar requires reachable unique leaves and a bounded program",()=>{
  for(const change of [
    {view:[100,120]},{view:null},{cuts:[]},{cuts:[[1,16,0]]},{cuts:[[1,32,12]]},
    {cuts:[[2,0,16],[1,16,12]]},{cuts:[[1,0,16],[2,8,16],[3,0,16]]},
    {faces:[{cell:4},{cell:5},{cell:4}]},{faces:[{cell:2},{cell:4}]},
    {faces:[{cell:4,rgb:[1,2,3]}]},{faces:[{cell:4,spans:[[0,1,2]]}]},
    {faces:[{cell:4,shift:[0,.5]}]},{faces:[{cell:1}]},{faces:Array(257).fill({cell:4})}
  ]) assert.throws(()=>lib.expand({...manual,structure:{...manual.structure,...change}}),/partition/);
  assert.throws(()=>lib.edit(manual,"face_2",{role:"screen"}),/geometry only/);
});
