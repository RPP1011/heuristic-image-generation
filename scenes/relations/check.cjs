// Recompute every foreground ID and box from only the prompt, the seed and
// the stored models. Requires Node 20+ after python unpack.py.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const engine=require('../vector/engine.js')(require('./parts.json'));
const solver=require('./planner.js')(require('./model.json'),engine);
const prompts=require('./prompts.json');
const rows=fs.readFileSync(0,'utf8').trim().split('\n').map(JSON.parse);
assert.equal(rows.length,640);
let accepted=0,rejected=0;
for(const row of rows){
  if(row.method==='legacy')continue;
  const p=prompts[+row.key.slice(0,2)];
  if(row.error){
    assert.throws(()=>solver.parse(p.text),/No recognized/);rejected++;continue;
  }
  const scene=solver.compose(solver.parse(p.text),row.seed,row.method);
  // Chromium and Node can differ in the last few bits of Math.exp.
  const normalize=x=>JSON.parse(JSON.stringify(x,(_,v)=>typeof v==='number'?+v.toFixed(7):v));
  assert.deepEqual(normalize(scene),normalize(row.program));
  for(const o of scene.objects){
    const [x,y,w,h]=o.box;
    assert(w>0&&h>0&&x>=0&&y>=0&&x+w<=1024&&y+h<=1024);
  }
  accepted++;
}
const a=solver.compose(solver.parse('A woman riding a horse'),83);
const b=solver.compose(solver.parse('A horse ridden by a woman'),83);
function canonical(p){
  return Object.fromEntries(p.objects.map(o=>[o.name,[o.ids,o.box.map(x=>Math.round(x*100))]]));
}
assert.deepEqual(canonical(a),canonical(b));
console.log('Replayed',accepted,'layouts and',rejected,'failures. Active/passive equivalence passed.');
