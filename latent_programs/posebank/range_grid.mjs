// Decode one contracted grid at a time, without reading any human drawings.
import {readFileSync,writeSync} from "node:fs";
import {createInterface} from "node:readline";
import {unpack,recipe,decode} from "./model.mjs";

const bank = unpack(readFileSync("run/posebank/bank.bin"));
const {words,grid} = JSON.parse(readFileSync("cache/posebank/grid.json"));
for await(const line of createInterface({input:process.stdin})){
  const [name,mask,t] = JSON.parse(line);
  const signs = words[name].masks[mask];
  const bytes = Buffer.alloc(grid.length * signs.length * 64 * 2 * 4);
  const scale = x => Math.sign(x) * Math.round(Math.abs(x)*t/127);
  let offset = 0;
  for(const [x,y] of grid){
    const pose = decode(bank,recipe(bank,name,scale(x),scale(y)),{signs});
    for(const part of pose.parts){
      for(const point of part.points){
        for(const v of point) offset = bytes.writeFloatLE(v,offset);
      }
    }
  }
  let n = 0;
  while(n < bytes.length) n += writeSync(1,bytes,n);
}
