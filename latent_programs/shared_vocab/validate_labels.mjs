// One JSON latent per line. Exercise the actual compiler and named entity paths.
import { createInterface } from "node:readline";
import { readFileSync } from "node:fs";
import { vocabulary } from "../../docs/generator/vocabulary.mjs";

const data = JSON.parse(readFileSync(new URL("../../docs/vocabulary.json",import.meta.url)));
const engine = vocabulary(data);
let photos=0, named=0;
for await (const line of createInterface({input:process.stdin})) {
  const latent = JSON.parse(line);
  const {entities} = engine.describe(latent);
  const pieces = latent.structure.pieces ?? [];
  if (pieces.length!==entities.length) throw Error("Missing entity bindings");
  for (const [i,entity] of entities.entries()) {
    const part = pieces[i];
    if (entity.path[2]!==i || (entity.role??null)!==(part.role??null)) throw Error("Role changed");
    if (part.parent!==undefined && entity.parent!==entities[part.parent].id) throw Error("Wrong parent");
    if (entity.role) named++;
  }
  photos++;
}
console.log(JSON.stringify({photos,named}));
