// Usage: node generate.cjs 'A red bus left of a blue car' 41215 > scene.svg
const fs=require('node:fs'), zlib=require('node:zlib');
const buffer=Buffer.concat([0,1].map(i=>fs.readFileSync(__dirname+'/model/part'+i+'.chunk')));
const [bank,credits]=JSON.parse(zlib.gunzipSync(buffer));
const engine=require('./engine.js')(bank);
const [prompt,number='41111']=process.argv.slice(2);
const seed=Number(number);
if(!prompt || !Number.isInteger(seed) || seed<0 || seed>4294967295){
  console.error('Pass a description and optional unsigned 32-bit seed.');
  process.exit(2);
}
try{
  const {svg,program}=engine.compose(prompt,seed);
  const sources=Object.fromEntries(program.flatMap(o=>o.ids.map(id=>[id,credits[id]])));
  const meta=JSON.stringify({prompt,seed,program,sources,
    adaptation:'Partial traces, palette and geometry edits. CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/',
    originals:'COCO 4 = CC BY 2.0, 5 = CC BY-SA 2.0'}).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
  process.stdout.write(svg.replace('</svg>',()=>'<metadata>'+meta+'</metadata></svg>')+'\n');
}catch(err){
  console.error(err.message);
  const alternate=require('./ground.js')(prompt,engine,require('../phrases.json').phrases);
  if(alternate)console.error('Possible simplification (details omitted): '+alternate.prompt);
  process.exitCode=1;
}
