// Run from latent_programs. Produce the exact grayscale arrays used by the reader.
import {readFileSync,writeFileSync} from "node:fs";
import assert from "node:assert/strict";
import { drawing } from "./draw.mjs";
import { render, visibility } from "../../docs/renderer.mjs";

const dev = process.argv.includes("--dev");
const methods = process.argv.slice(2).filter(s=>!s.startsWith("--"));
if (!methods.length) methods.push("pixels","strokes","consensus","unaligned");
const dir = "cache/partfirst/";
const size = 128;
for(const method of methods){
  const path=dev?dir+method+"-dev.json":"run/partfirst/"+method+".json";
  const programs=JSON.parse(readFileSync(path,"utf8"));
  const words=Object.keys(programs);
  const images=new Uint8Array(words.length*size*size);
  const records={};
  for(const [index,word] of words.entries()){
    const program=programs[word];
    const p=drawing(program);
    const {bytes}=await render(p,size);
    images.set(bytes.filter((_,i)=>i%4===0),index*size*size);
    if(!program.parts.length){ records[word]={parts:0}; continue; }
    const voteCounts=program.parts.map(part=>{
      const sources=new Set(part.sources);
      assert.ok(sources.size>=3 && [...sources].every(i=>Number.isInteger(i)&&i>=0&&i<48));
      return sources.size;
    });
    const {ids}=visibility(p,size);
    const before=JSON.stringify(p);
    const edited=JSON.parse(before);
    edited.groups.part_1.shift=[12,0];
    const moved=visibility(edited,size).ids;
    const after=(await render(edited,size)).bytes;
    const keys=[null,...Object.values(p.surfaces).sort((a,b)=>a.depth-b.depth).map(s=>s.parent)];
    const allowed=new Set();
    for(let i=0;i<ids.length;i++){
      if(ids[i]===moved[i]) continue;
      assert.ok(keys[ids[i]]==="part_1"||keys[moved[i]]==="part_1");
      allowed.add(Math.floor(i/(4*size))*size+Math.floor(i%(2*size)/2));
    }
    let changed=0;
    for(let i=0;i<bytes.length;i+=4) if(bytes[i]!==after[i]){
      assert.ok(allowed.has(i/4)); changed++;
    }
    records[word]={parts:program.parts.length,voteCounts,changed};
  }
  writeFileSync(dir+method+".gray",images);
  writeFileSync(dir+method+".order",JSON.stringify(words));
  if(!dev) writeFileSync("run/partfirst/"+method+"-edits.json",JSON.stringify(records,null,1)+"\n");
  console.log(method,words.length,"drawings",Object.values(records).filter(r=>r.changed).length,"effective edits");
}
