const fs=require('fs'),{createCanvas,loadImage}=require('@napi-rs/canvas'),rows=require('./work/chart.json')
const c=createCanvas(1120,1050),ctx=c.getContext('2d')
const ink='#192f37',teal='#076653',muted='#445e68'
function label(t,x,y,size,b=false,color=ink){ctx.fillStyle=color;ctx.font=(b?'bold ':'')+size+'px "DejaVu Sans"';ctx.fillText(t,x,y)}
ctx.fillStyle='#f6f6f0';ctx.fillRect(0,0,c.width,c.height)
label('HEURISTIC LEARNING     /     PART CONTROLS     07',32,37,16,true,teal)
label('Changing the wheels while keeping the same draw',30,91,37,true)
label('Original inputs held fixed down each column. The final column enlarges the left site of draw 1.',32,129,18,false,muted)
const names=[['Original','Six inputs only'],['Spacing','20% farther apart'],['Size','15% larger'],['Appearance','Left site only'],['Combined','All three edits']]
;(async()=>{
for(let i=0;i<5;i++){
 let y=154+169*i
 label(names[i][0],30,y+69,21,true,i===0?ink:teal)
 label(names[i][1],30,y+100,17,false,muted)
 for(let j=0;j<3;j++){
   let im=await loadImage(rows[i][j])
   ctx.drawImage(im,210+240*j,y+5,231,147)
   if(j===0)ctx.drawImage(im, (i===1||i===4?30:40)-18,38,36,36,940,y+5,147,147)
 }
}
label('The appearance edit changes a learned score. The two groups have no verified wheel-style labels.',32,1020,18,false,muted)
fs.writeFileSync((process.argv[2]||'.')+'/part_controls.png',c.toBuffer('image/png'))
})()
