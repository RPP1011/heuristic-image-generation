// Generate evaluation coordinates using only the compiled bank. See FIT.md.
import {createHash} from "node:crypto";
import {mkdirSync,readFileSync,writeFileSync} from "node:fs";
import {unpack,recipe,decode} from "./model.mjs";

const path = "cache/posebank/";
mkdirSync(path,{recursive:true});
const raw = readFileSync("run/posebank/bank.bin");
const bank = unpack(raw);
const seed = 71821, replicates = 8, steps = [-127,-64,0,64,127];
const grid = steps.flatMap(x => steps.map(y => [x,y]));
let state = seed;
function sign(){
  state = (Math.imul(1664525,state) + 1013904223) >>> 0;
  return state >= 2147483648 ? 1 : -1;
}

function masksFor(parts) {
  const active = parts.flatMap(({modes},i) => modes.flat().some(Boolean) ? [i] : []);
  const positive = parts.map(() => 1);
  const masks = [positive];
  for(let j=0; j<replicates; j++){
    const signs = positive.slice();
    if(active.length >= 2){
      // The two globally opposite masks generate identical families.
      do {
        for(const i of active.slice(1)) signs[i] = sign();
      } while (!signs.includes(-1));
    }
    masks.push(signs);
  }
  return {active,masks};
}

const sha = data => createHash("sha256").update(data).digest("hex");
const words = {};
for(const [index,{name,parts}] of bank.words.entries()){
  const {active,masks} = masksFor(parts);
  const bytes = Buffer.alloc(masks.length * grid.length * parts.length * 64 * 2 * 4);
  let offset = 0;
  for(const signs of masks){
    for(const [x,y] of grid){
      const pose = decode(bank,recipe(bank,name,x,y),{signs});
      for(const part of pose.parts){
        for(const point of part.points){
          for(const v of point) offset = bytes.writeFloatLE(v,offset);
        }
      }
    }
  }
  if(offset !== bytes.length) throw Error("Unexpected number of points for "+name);
  const file = "grid-"+index+".f32";
  writeFileSync(path+file,bytes);
  words[name] = {active,masks,file,sha256:sha(bytes)};
}
const info = {seed,replicates,grid,words,bank_sha256:sha(raw)};
writeFileSync(path+"grid.json",JSON.stringify(info)+"\n");
