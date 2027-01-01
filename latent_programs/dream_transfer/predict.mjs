// stdin is an array of raw prompts. Do not pass figures, test IDs or targets.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { withExamples } from "../../docs/generator/examples.mjs";
import * as browser from "../../docs/generator/index.mjs";

const read = name => JSON.parse(readFileSync(join(process.argv[2],name)));
const planner = withExamples(read("model.json"),read("bank.json"));
function run(engine,prompt,material) {
  let plan;
  try { plan = engine.plan(prompt,2024,...(engine === browser ? [] : [{material}])); }
  catch (e) { return {error:e.message}; }
  return {plan,scene:engine.build(plan)};
}
const prompts = JSON.parse(readFileSync(0));
console.log(JSON.stringify(prompts.map(prompt => ({
  browser:run(browser,prompt,false),
  frozen:run(planner,prompt,false),
  transfer:run(planner,prompt,true),
}))));
