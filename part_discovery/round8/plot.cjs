const fs=require('fs'),{createCanvas,loadImage}=require('@napi-rs/canvas'),{rows,photo}=require('./work/chart.json')
const canvas=createCanvas(1220,1060),g=canvas.getContext('2d')
const ink='#152f39',teal='#096c5e',muted='#4c646a'
function t(value,x,y,size,b=false,color=ink){g.fillStyle=color;g.font=(b?'bold ':'')+size+'px "DejaVu Sans"';g.fillText(value,x,y)}
g.fillStyle='#f6f6f0';g.fillRect(0,0,1220,1060)
t('HEURISTIC LEARNING     /     REPRESENTATION CAPACITY     08',32,38,16,true,teal)
t('What fits in a whole-image code?',30,94,43,true)
t('The first six held-out photographs, resized to 128 × 128. Each column keeps the same input.',32,133,19,false,muted)
const labels=[['Original','COCO unlabeled','128 × 128 RGB'],['6 values','Whole-image PCA','24 bytes'],['682 values','+ 682 positions','4,092 bytes'],['2,730 values','+ 2,730 positions','16,380 bytes'],['Fresh draws','Random input only','No source image']]
;(async()=>{
for(let i=0;i<5;i++){
 let y=158+i*168+(i===4?25:0)
 if(i===4){g.fillStyle='#c5d7cf';g.fillRect(32,y-19,1156,2)}
 t(labels[i][0],32,y+64,23,true,i===4?teal:ink)
 t(labels[i][1],32,y+98,18,false,muted);t(labels[i][2],32,y+125,17,false,muted)
 for(let j=0;j<6;j++)g.drawImage(await loadImage(rows[i][j]),242+j*160,y,151,151)
}
t('The last row is independent of the photos above. Byte counts exclude the shared model and file headers.',32,1041,17,false,muted)
fs.writeFileSync((process.argv[2]||'.')+'/latent_capacity.png',canvas.toBuffer('image/png'))
})()
