import assert from "node:assert/strict";
import {readFileSync,writeFileSync} from "node:fs";
import {unpack,decode,recipe,frame,trials} from "./model.mjs";
import {drawing} from "../partfirst/draw.mjs";
import {render} from "../../docs/renderer.mjs";

const dir="cache/posebank/";
const bank=unpack(readFileSync(dir+"extended.bin"));
const base=unpack(readFileSync("run/posebank/bank.bin"));
assert.deepEqual(bank.primitives,base.primitives);
const changed={},images=[];
for(const [i,item] of bank.words.entries()){
  assert.equal(item.name,base.words[i].name);
  if(base.words[i].parts.length>1){
    assert.deepEqual(item,base.words[i]);
    continue;
  }
  const poses=trials.map(([x,y])=>decode(bank,recipe(bank,item.name,x,y)));
  changed[item.name]=poses;
  for(const pose of poses){
    const {bytes}=await render(drawing(frame(pose)),128);
    images.push(Buffer.from(bytes.filter((_,k)=>k%4===0)));
  }
}
writeFileSync(dir+"sections.json",JSON.stringify(changed));
writeFileSync(dir+"sections.gray",Buffer.concat(images));
