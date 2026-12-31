// Offline inspection tool for the frozen programs. No new fit or query data.
// The scored renderer entry point stays fixed. --check compares its original
// RGB outputs against the exported scenes and verifies a subtree translation.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {photoScene} from "./scene.mjs";
import {render,visibility} from "../../../docs/renderer.mjs";

const library = JSON.parse(readFileSync("run/partfirst/photos/programs.json"));
const {words,size} = library;

const toScene=word=>photoScene(library,word);

async function check() {
  const bytes = readFileSync(0);
  assert.equal(bytes.length,words.length*16*size*size);
  let checks = 0;
  for (const [i,word] of words.entries()) {
    const p = toScene(word);
    const exported = await render(p,size);
    for (let j=0;j<size*size*4;j++) {
      if (j%4!==3) assert.equal(exported.bytes[j],bytes[i*16*size*size+j],word);
    }
    const names = Object.keys(p.groups);
    const selected = names.map(n => p.groups[n].parent).find(n => n?.startsWith("part_"));
    if (!selected) continue;
    const descendants = new Set([selected]);
    for (const n of names) if (descendants.has(p.groups[n].parent)) descendants.add(n);
    const before = visibility(p,size).materials;
    p.groups[selected].shift = [12,-6];
    const after = visibility(p,size).materials;
    Object.values(p.surfaces).forEach(({parent},j) => {
      const moved = descendants.has(parent);
      assert(Math.abs(after[j+1].x-before[j+1].x-(moved ? 12 : 0)) < 1e-8);
      assert(Math.abs(after[j+1].y-before[j+1].y-(moved ? -6 : 0)) < 1e-8);
    });
    checks++;
  }
  console.log(words.length,"exact RGB exports,",checks,"subtrees shifted independently");
}

const [word,name,dx,dy] = process.argv.slice(2);
if (word==="--check") await check();
else {
  const p = toScene(word);
  if (name) {
    assert(name in p.groups && name.startsWith("part_"));
    const shift = [Number(dx),Number(dy)];
    assert(shift.every(Number.isFinite));
    p.groups[name].shift = shift;
  }
  console.log(JSON.stringify(p,null,2));
}
