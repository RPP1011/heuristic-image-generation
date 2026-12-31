import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {compose, rank} from "../docs/prompts.mjs";

const memory = JSON.parse(readFileSync(new URL("../docs/prompt-memory.json",import.meta.url)));

test("the shipped vocabulary has distinct triples and bounded counts",()=>{
  for (const [head,rows] of Object.entries(memory.relations)) {
    const keys = new Set();
    for (const [prep,obj,n,global] of rows) {
      keys.add([prep,obj].join("/"));
      assert.ok(3<=n && n<=global && n<=memory.subjects[head]);
    }
    assert.equal(keys.size,rows.length);
    assert.ok(rank(head,memory).every(x=>Number.isFinite(x.score)));
  }
  for (const head of Object.values(memory.aliases)) assert.ok(Object.hasOwn(memory.relations,head));
});

test("an inferred setting retains explicit constraints including medium and time",()=>{
  const s = "A drawing of two striped zebras at sunset";
  const a = compose(s,2,memory);
  assert.equal(a.input,s);
  assert.equal(a.inferred.count,357);
  assert.equal(a.inferred.modifier.count,1460);
  assert.ok(a.prompt.startsWith("A drawing of two striped zebras in a grassy field at sunset."));
  assert.equal(a.defaults.lighting,undefined);
  assert.deepEqual(compose(s,2,memory),a);
  assert.ok(new Set(Array.from({length:15},(_,i)=>compose(s,i,memory).inferred.continuation)).size>1);
});

test("existing relations and negative constraints survive unchanged",()=>{
  for (const text of ["A vase under a table","No birds near the red boat","A street without cars","A dog to the right of a horse"]) {
    const result=compose(text,2,memory);
    assert.equal(result.inferred,null);
    assert.ok(result.prompt.startsWith(text+"."));
  }
  const choice = compose("A vase on",2,memory);
  assert.ok(choice.alternatives.every(r=>r.relation==="on"));
  assert.ok(choice.prompt.startsWith("A vase on a wooden table."));
});

test("an alias transfers only the context and a near spelling needs confirmation",()=>{
  const bird = compose("A sparrow",2,memory);
  assert.equal(bird.lookup.source,"WordNet");
  assert.equal(bird.lookup.head,"bird");
  assert.ok(bird.prompt.startsWith("A sparrow "));
  const miss = compose("a red bicyle",2,memory);
  assert.equal(miss.inferred,null);
  assert.equal(miss.lookup.suggestions[0].head,"bicycle");
  assert.ok(miss.prompt.startsWith("a red bicyle."));
  assert.equal(compose("quuxblorf",2,memory).inferred,null);
  assert.ok(compose("",2,memory).inferred);
});
