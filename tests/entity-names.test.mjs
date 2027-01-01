import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { vocabulary } from "../docs/generator/vocabulary.mjs";
import { resolveEntity, roles } from "../docs/generator/entities.mjs";
import { inspectSubject, subjects } from "../docs/mapping.mjs";

const data=JSON.parse(readFileSync(new URL("../docs/vocabulary.json",import.meta.url)));
const lib=vocabulary(data);
const manual={vocabulary:data.version,instances:[],structure:{
  split:156,panels:[{position:[196,96],size:[68,36]},{position:[60,96],size:[64,36]}],
  repeats:[{axis:"horizontal",origin:[116,52],length:32,spacing:28,count:3}]}};

test("names are optional, categorical and do not affect any rendered geometry or material",()=>{
  for(const [kind,id] of [["panel","panel_1"],["repeat","repeat_1"],["split","split"]]) {
    for(const role of Object.keys(roles[kind])) {
      const z=lib.edit(manual,id,{role});
      const {entities,scene}=lib.describe(z);
      assert.equal(resolveEntity(entities,role).id,id);
      assert.deepEqual(scene,lib.expand(manual));
      assert.deepEqual(lib.edit(z,id,{role:null}),manual);
    }
  }
  assert.throws(()=>lib.edit(manual,"panel_1",{role:"shelves"}),/Unknown panel/);
  assert.throws(()=>lib.edit(manual,"panel_1",{role:"__proto__"}),/Unknown panel/);
  assert.throws(()=>lib.edit(manual,"split",{role:{rgb:[42,27,12]}}),/Unknown split/);
  assert.throws(()=>lib.expand({...manual,structure:{splitRole:"bed_edge"}}),/Invalid structural/);
  assert.throws(()=>lib.edit(manual,"split",{move:[4,0]}),/vertically/);
  assert.throws(()=>lib.edit(manual,"panel_2",{move:[2,0]}),/Invalid structural/);
});

test("names resolve by position and follow new coordinates while IDs stay with their slots",()=>{
  let z=lib.edit(manual,"right panel",{role:"monitor_screen"});
  z=lib.edit(z,"panel_2",{role:"monitor_screen"});
  const rows=lib.describe(z).entities;
  assert.equal(resolveEntity(rows,"Right Computer-display").id,"panel_1");
  assert.throws(()=>lib.edit(z,"monitor",{move:[4,0]}),/Ambiguous.*panel_1, panel_2/);
  assert.throws(()=>lib.edit(z,"oven window",{move:[4,0]}),/No entity/);
  const moved=lib.edit(z,"right monitor",{move:[-160,4]});
  assert.deepEqual(moved.structure.panels[1],z.structure.panels[1]);
  assert.deepEqual(z.structure.panels[0].position,[196,96]);
  assert.equal(resolveEntity(lib.describe(moved).entities,"left monitor").id,"panel_1");
  const spec=lib.plan("two red pandas");
  assert.throws(()=>lib.edit(spec.latent,"red pandas",{move:[12,8]}),/Ambiguous/);
  const other=lib.edit(spec.latent,"left red panda",{move:[12,8]});
  assert.equal(other.instances.filter((v,i)=>v.position[0]!==spec.latent.instances[i].position[0]).length,1);
});

test("inspector follows renderer roots after a repeat count changes",()=>{
  const latent=lib.edit(lib.edit(manual,"repeat_1",{role:"shelves"}),"shelf boards",{count:4});
  const {scene}=lib.describe(latent);
  const rows=subjects({source:"vocabulary",latent},scene);
  const shelf=rows.find(r=>r.explicit.role==="shelves");
  assert.equal(Object.keys(inspectSubject(scene,shelf.roots).surfaces).length,4);
  const panel=rows.find(r=>r.explicit.id==="panel_1");
  assert.deepEqual(panel.explicit.path,["structure","panels",0]);
  assert.deepEqual(Object.keys(inspectSubject(scene,panel.roots).surfaces).sort(),["environment.5","environment.5.rim"]);
});
