// Run the fitted planner on device, independently of the training inputs.
import { readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { withExamples } from "../../../docs/generator/examples.mjs";

const [out, prompt] = process.argv.slice(2);
if (!prompt || !out)
  throw Error('Usage: node dream_transfer/bin/plan.mjs OUTPUT "your prompt"');
const read = name => JSON.parse(readFileSync(new URL(
  "../../run/dream_transfer/fit/" + name, import.meta.url)));
const engine = withExamples(read("model.json"),read("bank.json"));
const spec = engine.plan(prompt);
const scene = engine.build(spec);
mkdirSync(out, {recursive:true});
for (const [name,value] of [["plan",spec], ["scene",scene]]) {
  writeFileSync(join(out,name+".json"),JSON.stringify(value,null,2)+"\n",{flag:"wx"});
}
console.log(JSON.stringify(spec,null,2));
