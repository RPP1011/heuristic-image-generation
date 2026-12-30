// Minimal standalone example. Use the same foreground program four times.
const {render}=require('./draw.cjs');
const {createCanvas,loadImage}=require('@napi-rs/canvas');
const fs=require('node:fs');
const assert=require('node:assert/strict');

async function main(){
  const canvas=createCanvas(1552,522),g=canvas.getContext('2d');
  const scenes=['a brick wall and a wooden table','a white blanket','grass beneath trees','on a striped tablecloth'];
  g.fillStyle='#faf8f0';g.fillRect(0,0,1552,522);
  g.fillStyle='#18352d';g.font='bold 28px DejaVu Sans';
  g.fillText('One blue cup, four surface edits',18,40);
  g.font='18px DejaVu Sans';
  let original;
  const records=[];
  for(const [i,scene] of scenes.entries()){
    const {png,program}=await render('A blue cup.',548775,'directed',{scene});
    const {world,surfaces,...fixed}=program.plan;
    if(!original)original={fixed,raster:world.raster};
    assert.deepEqual({fixed,raster:world.raster},original);
    const x=18+381*i;
    g.fillText(scene,x,81);
    g.drawImage(await loadImage(png),x,99,371,371);
    records.push({text:program.text,seed:fixed.seed,mode:program.mode,scene,
      raster:world.raster,floor:surfaces.floor,back:surfaces.back,pattern:surfaces.pattern,
      sources:program.sources,license:program.license});
  }
  g.font='16px DejaVu Sans';
  g.fillText('Seed 548775   /   1024 × 1024 outputs   /   Photo adaptations CC BY-SA 4.0   /   Credits in demo.json',18,503);
  fs.writeFileSync('demo.jpg',canvas.toBuffer('image/jpeg',91));
  fs.writeFileSync('demo.json',JSON.stringify(records,null,2)+'\n');
}
main().catch(e=>{console.error(e);process.exitCode=1});
