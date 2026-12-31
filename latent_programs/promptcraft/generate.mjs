// Use the very same prompt writer and counts as the browser.
import {readFileSync} from "node:fs";
import {parseArgs} from "node:util";
import {compose} from "../../docs/prompts.mjs";

const {values,positionals} = parseArgs({
  options:{seed:{type:"string",default:"2"},json:{type:"boolean"},choice:{type:"string"}},
  allowPositionals:true,
});
const memory = JSON.parse(readFileSync(new URL("../../docs/prompt-memory.json",import.meta.url)));
const result = compose(positionals.join(" "),Number(values.seed),memory,
  values.choice == null ? undefined : Number(values.choice));
console.log(values.json ? JSON.stringify(result,null,2) : result.prompt);
