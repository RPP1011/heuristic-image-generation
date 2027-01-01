import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {vocabulary} from "../docs/generator/vocabulary.mjs";
const data=JSON.parse(readFileSync(new URL("../docs/vocabulary.json",import.meta.url)));
const engine=vocabulary(data);
const z={vocabulary:data.version,instances:[],structure:{
  pieces:[
    {form:"panel",outline:[8,12,115,6,108,112,5,100],view:"page"},
    {form:"panel",outline:[135,15,246,18,241,128,137,117],view:"page"},
    {form:"support",outline:[13,120,50,120,42,154,20,154],parent:0}
  ],views:{
    page:[{form:"paper",role:"window",box:[0,0,256,256],view:"card"}],
    card:[{form:"blue",role:"thumbnail",box:[32,8,240,244]}]
  }
}};
test("shared definition, two projections, one local edit and clipping",()=>{
  const before=engine.describe(z);
  const get=(r,id)=>r.entities.find(e=>e.id===id);
  const poly=(r,id)=>r.scene.surfaces[get(r,id).roots[0]].outline;
  for(const id of ["piece_1","piece_2"]) {
    const a=poly(before,id),b=poly(before,id+".1");
    a.forEach((v,i)=>assert.ok(Math.abs(v-b[i])<1e-6));
  }
  assert.deepEqual(get(before,"piece_1.1.1").path,get(before,"piece_2.1.1").path);
  const local=engine.edit(z,"piece_1.1.1",{move:[124,0]});
  const after=engine.describe(local);
  assert.deepEqual(local.structure.views,z.structure.views);
  assert.notDeepEqual(poly(before,"piece_1.1.1"),poly(after,"piece_1.1.1"));
  assert.deepEqual(poly(before,"piece_2.1.1"),poly(after,"piece_2.1.1"));
  assert.ok(Math.max(...poly(after,"piece_1.1.1").filter((_,i)=>i%2===0))<=115);
  const fully=engine.edit(z,"piece_1.1",{move:[256,0]});
  assert.deepEqual(get(engine.describe(fully),"piece_1.1.1").roots,[]);
  assert.deepEqual(engine.expand(engine.edit(fully,"piece_1.1",{move:[-256,0]})),before.scene);
  const shared=structuredClone(z);
  shared.structure.views.card[0].box[0]=82;
  for(const id of ["piece_1.1.1","piece_2.1.1"])assert.notDeepEqual(poly(before,id),poly(engine.describe(shared),id));
  assert.equal(before.scene.groups[get(before,"piece_3").roots[0]].parent,get(before,"piece_1").roots[0]);
});
test("reject recursive cycles, oversized expansion, stray keys and invalid display corners",()=>{
  for(const change of [
    s=>s.views.card[0].view="page",
    s=>s.views.card[0].view="missing",
    s=>s.views.card[0].pixels=[2,3],
    s=>s.views.card[0].box=[2,4,1,12],
    s=>s.pieces[0].outline=[10,1,25,25,25,1,10,25],
    s=>s.pieces[0].offsets={"3":[2,3]},
    s=>s.views.card=Array(33).fill(s.views.card[0]),
    s=>{s.views.page=Array(32).fill(s.views.page[0]);s.views.card=Array(16).fill(s.views.card[0]);}
  ]) {
    const input=structuredClone(z); change(input.structure);
    assert.throws(()=>engine.expand(input),/Invalid embedded view/);
  }
});
