// Lay out the first draws at 2x nearest-neighbor scale, without retouching.
const sharp = require('sharp'), fs = require('node:fs');
const html = fs.readFileSync('pet_gallery.html', 'utf8');
const {examples} = JSON.parse(html.split('const data=')[1].split(', el=id')[0]);
const items = [];
async function draw() {
  let svg = '<svg width="1280" height="662" xmlns="http://www.w3.org/2000/svg">';
  function label(x,y,t,s=18,bold=false,color='#15322f') {
    svg += '<text x="'+x+'" y="'+y+'" font-family="DejaVu Sans" font-size="'+s+'" font-weight="'+(bold?'bold':'normal')+'" fill="'+color+'">'+t+'</text>';
  }
  label(32,52,'Same shapes, same two photos',34,true);
  label(843,49,'First four draws per species  /  64 × 64',19);
  label(170,109,'Cats',23,true);
  label(720,109,'Dogs',23,true);
  label(32,181,'Original',20,true); label(32,209,'shoe seam',20);
  label(32,317,'Learned',20,true); label(32,345,'region',20);
  label(32,440,'Sources',20,true); label(32,473,'A in teal',18,true,'#00635f');label(32,501,'B in orange',17,true,'#a24c0a');
  label(32,586,'The learned region keeps one photo in areas with consistent detail. The outline stays fixed.',21);
  label(32,630,'Oxford-IIIT Pet · O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar · Original photos © their owners · Adapted images CC BY-SA 4.0',16);
  items.push({input:Buffer.from(svg+'</svg>'),left:0,top:0});
  for (let i=0;i<8;i++) for(const [j,name] of ['shoe','detail','map'].entries()) {
    const src=examples[i<4?i:i+8][name];
    const input=await sharp(Buffer.from(src.split(',')[1],'base64')).resize(128,128,{kernel:'nearest'}).png().toBuffer();
    items.push({input,left:170+134*i+(i>=4?14:0),top:125+136*j});
  }
  await sharp({create:{width:1280,height:662,channels:3,background:'#f3f3ec'}}).composite(items).png().toFile('pet_comparison.png');
}
draw().catch(err=>{console.error(err);process.exitCode=1});
