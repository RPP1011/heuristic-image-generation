import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import {join} from 'node:path';
import {plan,build} from '../../docs/generator/index.mjs';
import {render} from '../../docs/renderer.mjs';

const out = process.argv[2];
const save = (file,data)=>writeFileSync(join(out,file),JSON.stringify(data,null,2)+'\n');
const selected = JSON.parse(readFileSync(join(out,'selected.json')));
mkdirSync(join(out,'baseline'),{recursive:true});
for (const entry of selected) {
  let spec;
  try { spec=plan(entry.prompt,2024); }
  catch(e){entry.error=e.message;continue}
  entry.plan=spec;
  const model=build(spec);
  save('baseline/'+entry.number+'.scene.json',model);
  const {bytes}=await render(model,1024);
  writeFileSync(join(out,'baseline',entry.number+'.rgba'),bytes);
}
save('baseline/results.json',selected);
