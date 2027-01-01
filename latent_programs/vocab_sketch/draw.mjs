import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { unpack, frame, trials, recipe, decode } from "../posebank/model.mjs";
import { drawing } from "../partfirst/draw.mjs";
import { render } from "../../docs/renderer.mjs";

const cache = "cache/vocab_sketch/";
const dir = process.argv.includes("--trial") ? cache : "run/vocab_sketch/";
const bank = unpack(readFileSync(dir + "bank.bin"));
const storage = JSON.parse(readFileSync(dir+"storage.json"));
const added = bank.words.slice(storage.base_count);
assert.deepEqual(added.map(w=>w.name), Object.keys(storage.record_bytes));
const images = [];
for (const { name } of added) {
  for (const [x,y] of trials) {
    const program = decode(bank, recipe(bank,name,x,y));
    const { bytes } = await render(drawing(frame(program)),128);
    images.push(Buffer.from(bytes.filter((_,k)=>k%4===0)));
  }
}
writeFileSync(cache+"renders.gray", Buffer.concat(images));
