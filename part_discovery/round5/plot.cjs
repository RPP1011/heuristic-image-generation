const fs=require('fs'),{createCanvas,loadImage}=require('@napi-rs/canvas'),rows=require('./work/chart.json');
const c=createCanvas(1190,966),ctx=c.getContext('2d');
function label(t,x,y,size,b=false,color='#19323e'){ctx.fillStyle=color;ctx.font=(b?'bold ':'')+size+'px "DejaVu Sans"';ctx.fillText(t,x,y)}
const teal='#096c5e';
ctx.fillStyle='#f6f6f0';ctx.fillRect(0,0,1190,966);
label('HEURISTIC LEARNING    /    PART DISCOVERY    05',36,42,18,true,teal);
label('One learned pattern, three wider views',36,98,45,true);
label('Generated samples from cluster 104. Each row shows its first five draws, enlarged for inspection.',36,140,21);
(async()=>{
for(let i=0;i<4;i++){
 const y=170+i*186;
 label(['Original patch','Group 1','Group 2','Group 3'][i],36,y+49,23,true);
 label(['32 photos','70 photos','33 photos','25 photos'][i],36,y+83,19,false,teal);
 label(['40 × 40 px','80 × 80 px','80 × 80 px','80 × 80 px'][i],36,y+110,18);
 label(['Wheel','Light','Car wheel','Car wheel'][i],36,y+145,18,true,teal);
 for(let j=0;j<5;j++)ctx.drawImage(await loadImage(rows[i][j]),238+j*185,y,175,175);
}
label('Labels are blind AI reviewers’ descriptions. Photo counts refer to separate training examples per fit.',36,943,18);
fs.writeFileSync('round5/wheel_samples.png',c.toBuffer('image/png'));
})()
