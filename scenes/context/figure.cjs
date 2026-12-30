// Lay out a fixed subset of the rendered study images without retouching.
const sharp=require('sharp');
async function draw() {
 let svg='<svg width="1080" height="940" xmlns="http://www.w3.org/2000/svg">';
 const items=[];
 function text(x,y,value,size,bold=false,color='#142c2b') {
   svg+='<text x="'+x+'" y="'+y+'" font-family="DejaVu Sans" font-size="'+size+'" font-weight="'+(bold?'bold':'normal')+'" fill="'+color+'">'+value+'</text>';
 }
 text(30,49,'What does the setting add?',34,true);
 text(30,85,'First three prompts, seed A  /  1024 × 1024 renders shown at 240 px',20);
 ['Gray background','New scenery','Rebuilt texture','SANA-Sprint'].forEach((label,i)=>text(32+i*258,129,label,20,true));
 for(let i=0;i<3;i++)for(let j=0;j<4;j++){
  const sheet=j===2?'tex0':'0', left=[1,2,1,3][j]*240;
  const input=await sharp('sheets/'+sheet+'.webp').extract({left,top:i*480,width:240,height:240}).png().toBuffer();
  items.push({input,left:32+j*258,top:144+i*250});
 }
 text(32,916,'COCO adaptations · CC BY-SA 4.0 · Photo credits in the interactive study · SANA-Sprint 1.6B one-step reference',16);
 items.unshift({input:Buffer.from(svg+'</svg>'),top:0,left:0});
 await sharp({create:{channels:3,width:1080,height:940,background:'#f5f3ee'}}).composite(items).jpeg({quality:95}).toFile('scene_rows.jpg');
}
draw().catch(e=>{console.error(e);process.exitCode=1});
