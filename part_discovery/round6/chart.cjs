const fs=require('fs'),{createCanvas,loadImage}=require('@napi-rs/canvas'),rows=require('./work/chart.json');
const c=createCanvas(1140,950),g=c.getContext('2d')
const ink='#162d37',teal='#096c5e',muted='#455e65';
function label(t,x,y,size,b=false,color=ink){g.fillStyle=color;g.font=(b?'bold ':'')+size+'px "DejaVu Sans"';g.fillText(t,x,y)}
g.fillStyle='#f7f7f2';g.fillRect(0,0,c.width,c.height)
label('HEURISTIC LEARNING    /    PART DISCOVERY    06',32,37,16,true,teal)
label('What appears around two recurring parts?',30,90,42,true)
label('First four draws per fit   /   176 × 112 pixels   /   16 training photos per fit',32,128,20,false,muted)
const names=[['Subtype pairs','Two previously named','wheel-like subtypes'],['Sites hidden','Same draws above,','two regions filled in'],['Dense matches','Search across the','whole photograph'],['Feature IDs','Best relationship','from four dictionaries'],['Direction control','Same 16 photos as','the feature ID model']]
;(async()=>{
for(let i=0;i<5;i++){
 let y=155+149*i;
 label(names[i][0],32,y+43,21,true,i===1||i===4?teal:ink);
 for(let k=1;k<3;k++)label(names[i][k],32,y+46+26*k,17,false,muted)
 for(let j=0;j<4;j++)g.drawImage(await loadImage(rows[i][j]),246+218*j,y,209,133)
}
label('The control keeps the first location and pair distance, then randomizes direction before fitting.',32,928,18,false,muted)
fs.writeFileSync((process.argv[2]||'.')+'/vehicle_samples.png',c.toBuffer('image/png'))
})()
