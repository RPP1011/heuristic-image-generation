// Evaluate once per image. COCO annotation labels may include things the author did not mention.
const fs=require('fs'), createEngine=require('../vector/engine.js');
const planner=require('../relations/planner.js'), grounding=require('./ground.js');
const read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
const evidence=read('evidence.json');
const solver=planner(read('../relations/model.json'),createEngine(read('parts.json')));
const g=grounding(evidence,solver);
const audit=read('validation.json').map(r=>{
  const names=p=>[...new Set(p.items.map(o=>o.name))];
  const original=names(g.parse(r.text,false)),combined=names(g.parse(r.text));
  const linear=g.predict(r.text).filter(x=>x.score>=evidence.threshold).slice(0,4).map(x=>x.name);
  return {...r,original,combined,linear,selective:names(g.parse(r.text,true,true))};
});
const metrics={};
for(const name of ['original','linear','combined','selective']){
  let hits=0,actual=0,proposed=0,empty=0,exact=0;
  for(const row of audit){
    const p=row[name],y=row.labels;
    const h=p.filter(x=>y.includes(x)).length;
    hits+=h;actual+=y.length;proposed+=p.length;
    if(!p.length)empty++;
    if(h===p.length&&h===y.length)exact++;
  }
  metrics[name]={hits,actual,proposed,precision:hits/proposed,recall:hits/actual,
    microF1:2*hits/(actual+proposed),empty,exact};
}
const assert=require('node:assert/strict');
assert.deepEqual(g.parse('A cup to the left of a bottle on a kitchen counter.',true,true).items.map(o=>o.name),['cup','bottle']);
const check=(t)=>g.parse(t,true);

assert.equal(check('People standing in line beside a food truck.').links[0].r,'beside');
assert.equal(check('A red bicycle to the left of a yellow bus.').links[0].r,'left');
assert.equal(check('A bicycle ridden by a man.').links[0].s,1);
assert.equal(check('Two cats on a couch.').items.filter(t=>t.name==='cat').length,2);
assert.equal(check('A computer and a laptop.').items.filter(t=>t.name==='laptop').length,2);
assert.equal(check('A laptop computer.').items.filter(t=>t.name==='laptop').length,1);
assert.equal(new Set(audit.map(r=>r.image)).size,audit.length);
fs.writeFileSync('objects.json',JSON.stringify(audit)+'\n');
fs.writeFileSync('validation_report.json',JSON.stringify({images:audit.length,metrics},null,2)+'\n');
console.log(audit.length,metrics);
