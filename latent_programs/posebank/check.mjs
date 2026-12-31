import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {unpack,expand,decode,recipe,trials} from "./model.mjs";

const dist="run/posebank/";
const data=readFileSync(dist+"bank.bin");
const stats=JSON.parse(readFileSync(dist+"storage.json"));
const base=JSON.parse(readFileSync("run/partfirst/strokes.json"));
const bank=unpack(data);
assert.equal(data.length,stats.bytes);
assert.equal(stats.sha256,createHash("sha256").update(data).digest("hex"));
assert.equal(stats.breakdown.primitives,bank.primitives.length*14);
assert.equal(new Set(bank.primitives.map(v=>JSON.stringify(v))).size,bank.primitives.length);
assert.throws(()=>unpack(data.subarray(0,-1)));
assert.throws(()=>recipe(bank,"crab",1.5,2));
assert.throws(()=>recipe(bank,"crab",-128,0));
assert.throws(()=>recipe(bank,"unknown",0,0));
assert.throws(()=>decode(bank,[0,0,128]));
const before=JSON.stringify(bank);
let modes=0, edges=0;
const uses=bank.primitives.map(()=>new Set());
for (const [i,word] of bank.words.entries()){
  const {name,parts}=word;
  for(const part of parts){
    for(const {id} of part.segments){
      uses[id].add(name);
      edges++;
    }
  }
  const rest=decode(bank,recipe(bank,name,0,0));
  let active=false;
  const z=recipe(bank,name,87,-97);
  assert.deepEqual(Array.from(z),[i,87,159]);
  for(const [a,b] of [...trials,[87,-97],[-127,127],[127,127]]){
    const code=recipe(bank,name,a,b);
    assert.equal(code.byteLength,3);
    const scene=decode(bank,code);
    for(const [slot,{points}] of scene.parts.entries()){
      assert.equal(points.length,64);
      points.forEach(([x,y],idx)=>{
        assert(Number.isFinite(x+y));
        if(!a && !b){
          const [u,v]=base[name].parts[slot].points[idx];
          assert(Math.hypot(x-u,y-v)<=2.250001);
        }
      });
      if(JSON.stringify(points)!==JSON.stringify(rest.parts[slot].points))active=true;
    }
  }
  assert.equal(active,parts.length>1);
  if(active)modes++;
}
assert.equal(edges,stats.references);
assert(uses.every(s=>s.size>=2));
assert.equal(JSON.stringify(bank),before);
// A manual recipe and shared edit. Find a curve referenced by many
// subjects, then change only its interior samples. No retargeting.
const manual=recipe(bank,"crab",95,-51);
assert.deepEqual(Array.from(manual),[38,95,205]);
const shared=structuredClone(bank);
const key=uses.findIndex((u,i)=>i>0 && u.size>=40);
assert(key>0);
for(const point of shared.primitives[key].slice(1,-1))point[1]+=14;
let affected=0;
for(const [idx,word] of bank.words.entries()){
  let changed=false;
  word.parts.forEach((part,i)=>{
    const delta=JSON.stringify(expand(shared,part))!==JSON.stringify(expand(bank,part));
    assert.equal(delta,part.segments.some(s=>s.id===key));
    if(delta)changed=true;
  });
  for(const [x,y] of trials) {
    const z=recipe(bank,word.name,x,y);
    assert.equal(JSON.stringify(decode(bank,z))!==JSON.stringify(decode(shared,z)),changed);
  }
  if(changed)affected++;
}
assert.equal(affected,uses[key].size);
// A local occurrence edit in the neutral layout must leave its siblings intact.
const local=structuredClone(bank);
const changed=local.words[manual[0]].parts[0].segments[0];
changed.to[0]+=3;
const neutral=recipe(bank,"crab",0,0);
const a=decode(bank,neutral).parts,b=decode(local,neutral).parts;
assert.notDeepEqual(a[0],b[0]);
assert.deepEqual(a.slice(1),b.slice(1));
assert.equal(JSON.stringify(bank),before);
console.log({modes,edges,key,affected,manual:Array.from(manual)});
