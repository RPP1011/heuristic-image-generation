// Previously published development prompts. Measure syntax and projection only.
const fs=require('fs'), engine=require('./engine.js')(require('./parts.json'));
const phrases=require('../phrases.json').phrases, suggest=require('./ground.js');
const prompts=require('../context/prompts.json');
const report=prompts.map(p=>{
  let strict=true;
  try{engine.parse(p.text)}catch{strict=false}
  const reduced=strict?null:suggest(p.text,engine,phrases);
  if(reduced||strict)engine.compose(strict?p.text:reduced.prompt,p.seeds[0]);
  return {index:p.index,text:p.text,strict,reduced};
});
console.log({strict:report.filter(o=>o.strict).length,reduced:report.filter(o=>o.reduced).length,
  unsupported:report.filter(o=>!o.strict&&!o.reduced).length});
fs.writeFileSync('coverage.json',JSON.stringify(report,null,2)+'\n');
