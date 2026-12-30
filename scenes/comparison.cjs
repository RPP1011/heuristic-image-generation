// Crop the first three fixed examples out of each contact sheet without retouching.
const sharp = require('sharp');
async function main() {
 const layers=[];
 let s='<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="1014">';
 function label(x,y,str,size,weight=400,color='#152e2b') {
  s+='<text x="'+x+'" y="'+y+'" font-family="DejaVu Sans" fill="'+color+'" font-size="'+size+'" font-weight="'+weight+'">'+str+'</text>';
 }
 label(27,44,'Heuristic Learning  /  09',26,700);
 label(682,43,'First three prompts  ·  1024 × 1024',20);
 const x=[218,501,784];
 label(x[0],92,'Zebra left of red suitcase',19,700);
 label(x[1],92,'Two blue birds',19,700);
 label(x[2],92,'Orange above green bowl',18,700);
 for(const [k,[file,t,sub]] of [['preview','Photo blend','Uses photo crops'],['fused','Detail fusion','No photos loaded'],['sprint','SANA-Sprint','1.6B  /  one step']].entries()){
  const y=112+k*282;
  label(27,y+128,t,22,700);
  label(27,y+159,sub,17,400,'#42605b');
  for(let i=0;i<3;i++){
   const input=await sharp(file+'.jpg').extract({left:i*352,top:0,width:352,height:352}).resize(269).png().toBuffer();
   layers.push({input,top:y,left:x[i]});
  }
 }
 label(26,985,'COCO composites · CC BY-SA 4.0 · Photo credits in the comparison gallery · SANA-Sprint reference',18);
 layers.unshift({input:Buffer.from(s+'</svg>'),left:0,top:0});
 await sharp({create:{width:1080,height:1014,channels:3,background:'#f7f5ef'}}).composite(layers).jpeg({quality:92}).toFile('first_three.jpg');
}
main().catch(e=>{console.error(e);process.exitCode=1});
