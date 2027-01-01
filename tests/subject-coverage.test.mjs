import test from "node:test";
import assert from "node:assert/strict";
import { build, plan } from "../docs/generator/index.mjs";
import { visibility } from "../docs/renderer.mjs";

// All 80 COCO object labels, in category ID order. A generic "boat" can
// demonstrate a sailboat, but it gives no evidence of other types of boat.
const labels = [
  "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
  "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
  "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
  "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle",
  "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange",
  "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed",
  "dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
  "toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush",
];
const targets = {
  train:"locomotive", boat:"boat_1", bird:"gull_1", cup:"mug_1", apple:"apple_1", vase:"vase",
};

test("COCO label coverage requires a matching, visible subject", t=>{
  assert.equal(new Set(labels).size,80);
  const accepted=[];
  for (const noun of labels) {
    let spec;
    try { spec=plan(noun,2); }
    catch (error) {
      assert.match(error.message,/Name a lighthouse/);
      continue;
    }
    assert.deepEqual(spec.unparsed,[]);
    assert.ok(targets[noun],"Classify the new match for "+noun);
    const p=build(spec);
    const owners=[null,...Object.values(p.surfaces).sort((a,b)=>a.depth-b.depth).map(s=>s.parent)];
    const samples=visibility(p,128).ids.filter(id=>owners[id]===targets[noun]).length;
    assert.ok(samples>20,noun+" must be visible");
    accepted.push(noun);
  }
  t.diagnostic(accepted.length+"/"+labels.length+" visible subjects: "+accepted.join(", "));
  assert.deepEqual(accepted,Object.keys(targets));
});

import { readFileSync } from "node:fs";
import { vocabulary } from "../docs/generator/vocabulary.mjs";

test("COCO label coverage through the shared dictionary",t=>{
  const lib=vocabulary(JSON.parse(readFileSync(new URL("../docs/vocabulary.json",import.meta.url))));
  const accepted=labels.filter(noun=>lib.contains(noun));
  for(const noun of accepted) {
    const spec=lib.plan(noun);
    assert.equal(spec.latent.instances.length,1);
    assert.deepEqual(spec.unparsed,[]);
    assert.ok(visibility(lib.build(spec),128).ids.filter(id=>id>1).length>20,noun);
  }
  t.diagnostic(accepted.length+"/"+labels.length+" have a visible catalog entry");
  assert.ok(accepted.length>=69);
});
