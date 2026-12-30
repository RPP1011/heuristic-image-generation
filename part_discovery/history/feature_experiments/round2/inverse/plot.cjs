const fs=require('fs'),{createCanvas,loadImage}=require('@napi-rs/canvas');
const {ids,metrics,images}=require('./gallery_data.json');
const c=createCanvas(1580,1276),g=c.getContext('2d');
function label(s,x,y,size,color='#193743',bold=false){g.font=(bold?'bold ':'')+size+'px "DejaVu Sans"';g.fillStyle=color;g.fillText(s,x,y)}
g.fillStyle='#f5f6f2';g.fillRect(0,0,c.width,c.height);
label('HEURISTIC LEARNING    /    80 HELD-OUT PHOTOS',42,43,20,'#177364',true)
label('How much of the image survives each representation?',42,97,43,'#142f3a',true)
label('Each column decodes a different feature record from the same photo. Scores are average RGB PSNR across all 80 photos.',42,140,22);
(async()=>{
for(let [j,[key,caption]] of [['source','Input'],['full','71 features'],['mean10','10-bit color'],['L0','L0 · Patch IDs'],['L1','L1 · Patterns'],['L2','L2 · Groups']].entries()){
 let x=42+j*252;
 label(caption,x,196,23,'#123640',true);
 label(j?metrics[key][0].toFixed(2)+' dB':'168 × 168 pixels',x,227,21,'#147062');
 for(let i=0;i<4;i++){
 const a=await loadImage(Buffer.from(images[key][i],'base64'));
 g.drawImage(a,x,250+246*i,236,236);
 }
}
label('First four validation images in fixed order   ·   COCO '+ids.slice(0,4).join(', ')+'   ·   Higher dB means lower pixel error.',42,1259,19);
fs.writeFileSync('round2/inverse/feature_reconstruction.png',c.toBuffer('image/png'));
})();
