// Create all measurements with the deployed decoder and shared scene renderer.
import {readFileSync,writeFileSync,mkdirSync} from "node:fs";
import {unpack,recipe,decode,trials,frame} from "./model.mjs";
import {drawing} from "../partfirst/draw.mjs";
import {render} from "../../docs/renderer.mjs";

const dir="cache/posebank/";
mkdirSync(dir,{recursive:true});
const bank=unpack(readFileSync("run/posebank/bank.bin"));
const original=JSON.parse(readFileSync("run/partfirst/strokes.json"));
const expanded={}, results={};
let seed=0x31f06c8b;
function sign(){
  seed=(Math.imul(1664525,seed)+1013904223)>>>0;
  return seed>=2147483648?1:-1;
}

function contactError(word,pose,base){
  return word.contacts.map(([i,a,j,b])=>{
    const delta=k=>pose.parts[i].points[a][k]-pose.parts[j].points[b][k]
                   -base.parts[i].points[a][k]+base.parts[j].points[b][k];
    return Math.hypot(delta(0),delta(1));
  });
}

for(const word of bank.words){
  const {name}=word;
  const codes=trials.map(([x,y])=>recipe(bank,name,x,y));
  const poses=codes.map(z=>decode(bank,z));
  expanded[name]=poses;
  const scrambled=codes.slice(1).map(z=>decode(bank,z,{signs:word.parts.map(sign)}));
  const contacts=(p)=>contactError(word,p,poses[0]);
  results[name]={original:[original[name]],bank:poses,scrambled,
    bound:poses.slice(1).flatMap(contacts),
    free:codes.slice(1).flatMap(z=>contacts(decode(bank,z,{contacts:false})))};
}
writeFileSync(dir+"expanded.json",JSON.stringify(expanded));

const gaps=(key)=>Object.values(results).flatMap(x=>x[key]);
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const errors=bank.words.flatMap(({name})=>expanded[name][0].parts.flatMap(({points},i)=>
  points.map(([x,y],k)=>{
    const [u,v]=original[name].parts[i].points[k];
    return Math.hypot(x-u,y-v);
  })));
const diagnostics={maxError:Math.max(...errors),meanError:mean(errors),
  contacts:gaps("free").length,meanFree:mean(gaps("free")),meanBound:mean(gaps("bound")),
  peakFree:Math.max(...gaps("free")),peakBound:Math.max(...gaps("bound"))};
console.log(diagnostics);
writeFileSync("run/posebank/fidelity.json",JSON.stringify(diagnostics,null,2)+"\n");
if(!process.argv.includes("--vectors")){
  writeFileSync(dir+"order.json",JSON.stringify(Object.keys(results)));
  for(const key of ["bank","scrambled","original"]){
    const rows=Object.values(results).flatMap(item=>item[key]);
    const images=new Uint8Array(rows.length*128*128);
    for(const [idx,program] of rows.entries()){
      const {bytes}=await render(drawing(frame(program)),128);
      for(let j=0;j<128*128;j++)images[idx*128*128+j]=bytes[4*j];
    }
    writeFileSync(dir+key+".gray",images);
    console.log(key,rows.length);
  }
}
