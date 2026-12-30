// Exhaust the literal catalog. This checks the compiler, not image quality.
const {run} = require('./draw.cjs');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const roles = {wheels:'two wheels', ears:'two ears', wings:'a pair of wings',
  smile:'a smiling face', handle:'a handle', dial:'clock hands'};
const hosts=Object.keys(JSON.parse(fs.readFileSync('../strokes/data_hashes.json','utf8')).vectors).sort();
assert.equal(hosts.length,345);
const failures=[];
let compiled=0, count=0;
for(const name of hosts){
  for(const [role,phrase] of Object.entries(roles)){
    const caption=name+' with '+phrase;
    const plan=run(caption,73);
    count++;
    if(!plan.applied||plan.objects[0].name!==name){
      failures.push({name,role,substitute:plan.objects[0]?.name??null});
      continue;
    }
    compiled++;
    assert.equal(plan.request[0].role,role);
    assert.equal(plan.objects.length,['wheels','ears','wings'].includes(role)?3:2);
    for(const layer of plan.objects){
      assert.ok(layer.ops.length>0 && layer.scale>0);
      assert.ok([layer.scale,...layer.xy,...layer.center].every(Number.isFinite));
    }
  }
}
const result={count,compiled,failures};
fs.writeFileSync('coverage.json',JSON.stringify(result,null,2)+'\n');
console.log(compiled,'/',count,'parsed and placed. Unresolved hosts:',[...new Set(failures.map(r=>r.name))]);
