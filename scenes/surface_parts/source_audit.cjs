// Export canonical fragment radiance before deformation, solely for the reuse audit.
const fs=require('node:fs');
const model=JSON.parse(fs.readFileSync('textures.json'));
const paint=require('./surface.js')(null,null,model);
fs.mkdirSync('raw',{recursive:true});
for(const id of Object.keys(model.fields)){
  const fields=['coarse','predict','coded','scramble'].map(k=>Buffer.from(paint.decode(id,k)));
  fs.writeFileSync('raw/'+id+'.rgb',Buffer.concat(fields));
}
