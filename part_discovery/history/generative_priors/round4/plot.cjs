const {createCanvas,loadImage}=require('@napi-rs/canvas'),fs=require('fs'),data=require('./work/preview.json');
const c=createCanvas(1040,1004),ctx=c.getContext('2d');
function text(s,x,y,n,b=false,color='#183742'){ctx.fillStyle=color;ctx.font=(b?'bold ':'')+n+'px "DejaVu Sans"';ctx.fillText(s,x,y)}
ctx.fillStyle='#f7f7f2';ctx.fillRect(0,0,c.width,c.height);
const teal='#06695c';
text('HEURISTIC LEARNING    /    GENERATION    04',36,40,17,true,teal);
text('What the models generate from noise',36,92,39,true);
text('First four draws per model, in order. All three use the same decoder.',36,128,22);
(async()=>{
for(const [j,[k,name]] of [['ar','Raster'],['mixture','Global spectrum'],['tree','Coarse to fine']].entries()){
 let y=154+j*194;
 text(name,36,y+84,20,true);
 text(['Local prediction','Frequency bands','Spatial hierarchy'][j],36,y+112,16,false,teal);
 for(let i=0;i<4;i++)ctx.drawImage(await loadImage(data[k][i]),238+i*193,y,183,183)
}
ctx.fillStyle='#cadbd2';ctx.fillRect(36,747,968,2);
text('Same score, lost shapes',36,791,27,true);
text('Each of these two models gives its',36,835,18);
text('altered and original grids equal scores.',36,861,18);
text('All three images at right start from',36,903,18);
text('features of the same held-out photo.',36,929,18);
for(const [i,[k,t]] of [['observed','Real grid'],['ar_scramble','Raster shuffle'],['mixture_scramble','Global shuffle']].entries()){
const x=431+i*193;
ctx.drawImage(await loadImage(data[k][0]),x,770,183,183);
text(t,x,981,18,true,teal);
}
fs.writeFileSync('round4/generation_results.png',c.toBuffer('image/png'))
})()
