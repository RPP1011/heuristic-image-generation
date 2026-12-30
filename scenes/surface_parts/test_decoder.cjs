const fs=require('node:fs');
const assert=require('node:assert/strict');
const engine=require(fs.existsSync('engine.js')?'./engine.js':'../vector/engine.js');
const create=require('./surface.js');
const bank=JSON.parse(fs.readFileSync('parts.json'));
const data=JSON.parse(fs.readFileSync('textures.json'));
const render=engine(bank);
const paint=create(render,bank,data);
const fieldIds=Object.keys(data.fields);
assert.equal(fieldIds.length,640);
for(const id of fieldIds){
  const f=data.fields[id];
  assert.equal(atob(f.base).length,32*32*3);
  assert.deepEqual(f.detail.map(x=>atob(x).length),[512,2048,8192]);
}
const id=fieldIds[0];
const outputs=['coarse','predict','coded','scramble'].map(mode=>paint.decode(id,mode));
assert(outputs.every(o=>o.length===256*256*3));
for(let i=1;i<4;i++)assert(Buffer.compare(Buffer.from(outputs[i-1]),Buffer.from(outputs[i]))!==0);
const coarseOnly=structuredClone(data.fields[id]);
delete coarseOnly.detail;
const blind=create(render,bank,{fields:{[id]:coarseOnly},filters:data.filters});
for(const [i,mode] of ['coarse','predict'].entries()){
  assert.deepEqual(blind.decode(id,mode),outputs[i]);
}
for(const name of render.names){
  const a=render.compose(name,87),b=render.compose(name,87,{blind:true,clear:true});
  assert.deepEqual(a.program,b.program);
  assert(a.program[0].ids.every(k=>data.fields[k]));
}
console.log('Decoded four modes. Prediction needs no detail codes. Checked 640 fragments and all 80 classes.');
