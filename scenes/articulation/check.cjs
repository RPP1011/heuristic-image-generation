const assert=require('node:assert/strict');
const fs=require('node:fs');
const engine=require('../vector/engine.js')(require('./parts.json'));
const solver=require('../relations/planner.js')(require('../relations/model.json'),engine);
const rig=require('./control.js')(require('./atlas.json'),solver);
const prompts=require('./prompts.json');
const rows=fs.readFileSync(0,'utf8').trim().split('\n').map(JSON.parse);
const by=new Map(rows.map(r=>[r.method+r.key,r]));
assert.equal(by.size,560);
const normalized=x=>JSON.parse(JSON.stringify(x,(_,v)=>typeof v==='number'?+v.toFixed(6):v));
for(const row of rows){
  const i=+row.key.slice(0,2),p=prompts[i];
  assert.equal(row.seed,p.seeds[+row.key.at(-1)]);
  const scene=rig.compose(solver.parse(p.text),p.text,row.seed,row.method);
  assert.deepEqual(normalized(scene),normalized(row.program));
  const base=by.get('plan'+row.key).program;
  for(const [slot,o] of scene.objects.entries()){
    assert(o.box.every(Number.isFinite)&&o.box[2]>0&&o.box[3]>0);
    if(o.pose){
      assert.equal(o.ids.length,0);
      assert.equal(o.pose.joints.length,13);
      for(const [x,y] of o.pose.joints)assert(x>=0&&x<=1024&&y>=0&&y<=1024);
      const prior=by.get('blind'+row.key).program.objects[slot].pose;
      for(const k of ['complexion','palette'])assert.equal(o.pose[k],prior[k]);
      if(row.method==='contact'){
        const d=by.get('distinct'+row.key).program.objects[slot].pose;
        assert.equal(o.pose.action,d.action);assert.equal(o.pose.mode,d.mode);
        if(!o.pose.contact)assert.deepEqual(normalized(o.pose.joints),normalized(d.joints));
      }
    }else{
      assert.deepEqual(o.ids,base.objects[slot].ids);
      if(row.method!=='contact')assert.deepEqual(normalized(o.box),normalized(base.objects[slot].box));
    }
  }
}
for(const action of rig.actions){
  const a=rig.compose(solver.parse('A person'),'A person',12,'action',action);
  assert.equal(a.objects[0].pose.action,action);
}
console.log('Replayed 560 programs. Appearance controls, source IDs, joints and all overrides verified.');
