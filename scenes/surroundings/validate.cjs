// Score material choices against the validation masks. Text is the only predictor input.
const fs=require('node:fs'),z=require('node:zlib');
const read=p=>JSON.parse(fs.readFileSync(p));
const root='../frames/checkpoint/';
const frames=JSON.parse(z.gunzipSync(Buffer.concat(fs.readdirSync(root).filter(f=>f.endsWith('.chunk')).sort().map(f=>fs.readFileSync(root+f)))));
const model=read('surface.json'),est=require('./estimate.js')(frames,model);
const land=require('../settings/environment.js')(read('world.json'));
const source=require('node:vm');
const box={worldModel(){return {run(){return {setting:{inside:false,layers:[],horizon:.5}}}}},surfaceEstimator:require('./estimate.js')};
source.runInNewContext(fs.readFileSync('surfaces.js','utf8'),box);
const renderer=box.surfaceModel({scenes:frames,surfaces:model});
const held=read('validation.json'),train=new Set(frames.frames.map(r=>r[0]));
const results=[];
for(const [id,[text,a,b]] of Object.entries(held)){
  if(train.has(+id))throw Error('Training overlap');
  const q=renderer.run(text,0,'fitted').surfaces,e=q.estimate,v=land.infer(text,0);
  const ground=v.ground;
  const wall=v.inside?'wall':v.skyline;
  results.push([+id,a,b,...[...est.prior,ground,wall,...e.choices.map(r=>r[0].name),e.base,e.back,q.floor,q.back].map((s,k)=>(k%2?model.back:model.base).indexOf(s)+1)]);
}
fs.writeFileSync('predictions.json',JSON.stringify(results)+'\n');
console.log(results.length,'predictions',est.prior);
