import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { vocabulary } from "../docs/generator/vocabulary.mjs";
import { inspectSubject, subjects } from "../docs/mapping.mjs";
import { render, visibility } from "../docs/renderer.mjs";

const data=JSON.parse(readFileSync(new URL("../docs/vocabulary.json",import.meta.url)));
const lib=vocabulary(data);

test("every concept can be addressed and every variant has visible geometry",()=>{
  for(const [key,c] of Object.entries(data.concepts)) {
    const z=lib.plan(key).latent;
    assert.deepEqual(z.instances.map(r=>r.concept),[key]);
    for (const variant in c.variants) {
      z.instances[0].variant=variant;
      const p=lib.expand(z);
      assert.ok(visibility(p,64).ids.some(id=>id>1),key+" "+variant);
    }
  }
});
test("longest noun, counts, color modifier, support and palette",()=>{
  const plan=s=>lib.plan(s).latent;
  const z=plan("two red pandas resting on a tree branch");
  assert.deepEqual(z.instances.map(r=>r.concept),["branch","red_panda","red_panda"]);
  assert.notEqual(z.instances[1].position[1],z.instances[2].position[1]);
  assert.ok(!z.instances[1].color);
  const p=plan("an orange bicycle and an orange on a blue background");
  assert.deepEqual(p.instances.map(r=>r.concept),["bicycle","orange"]);
  assert.deepEqual(p.instances[0].color,[230,112,40]);
  assert.deepEqual(p.background,[34,98,154]);
  assert.equal(plan("portrait of a woman").instances.length,1);
  assert.equal(plan("a dog").instances[0].variant,"photo");
  assert.equal(plan("sketch of a dog").instances[0].variant,"sketch");
  assert.throws(()=>plan("unlisted blorf"),/No subject/);
  assert.throws(()=>plan("17 birds"),/sixteen/);
});
test("one child edit changes just that instance, shared storage is immutable",async()=>{
  const original=JSON.stringify(data);
  const spec=lib.plan("two red pandas");
  const a=lib.build(spec);
  const before=(await render(a,128)).bytes;
  const edited=structuredClone(spec.latent);
  edited.instances[0].joints={right_head:{turn_deg:22}};
  const b=lib.expand(edited), after=(await render(b,128)).bytes;
  const rows=subjects(spec,b);
  assert.equal(rows.length,2);
  assert.deepEqual(inspectSubject(a,rows[1].roots),inspectSubject(b,rows[1].roots));
  let changed=0;
  for(let i=0;i<before.length;i++) if(before[i]!==after[i]){
    assert.ok(Math.floor(i/4)%128<64);
    changed++;
  }
  assert.ok(changed>100);
  assert.equal(JSON.stringify(data),original);
  assert.deepEqual(lib.build(spec),a);
  const child=lib.expand({vocabulary:data.version,instances:[{concept:"red_panda",part:"right_head"}]});
  assert.ok(Object.keys(child.surfaces).length<Object.keys(a.surfaces).length/2);
  assert.throws(()=>lib.expand({...edited,vocabulary:"stale"}),/revision/);
  assert.throws(()=>lib.expand({...edited,instances:[{concept:"red_panda",joints:{missing:{}}}]}),/joint/);
});
test("stripe binding and independently adjustable poses",async()=>{
  const spec=lib.plan("a striped elephant and a striped dog");
  const p=lib.build(spec);
  assert.deepEqual(Object.keys(p.patterns),["stripes"]);
  const a=(await render(p,96)).bytes;
  spec.latent.patterns.stripes.angle+=45;
  assert.notDeepEqual((await render(lib.build(spec),96)).bytes,a);
  const z=lib.plan("sketch of two horses").latent;
  const original=lib.expand(z);
  z.instances[1].pose=[120,72];
  const changed=lib.expand(z);
  assert.deepEqual(inspectSubject(changed,["horse_1"]),inspectSubject(original,["horse_1"]));
  assert.notDeepEqual(inspectSubject(changed,["horse_2"]),inspectSubject(original,["horse_2"]));
});
