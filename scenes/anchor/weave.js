// Decode only masked high-frequency residuals. Base colors and source IDs stay fixed.
const relief=new Map();
async function loadDetail(data){
  for(const [key,s] of Object.entries(data)){
    const im=new Image();
    im.src='data:image/jpeg;base64,'+s;await im.decode();
    const c=document.createElement('canvas');c.width=c.height=480;
    const g=c.getContext('2d');g.drawImage(im,0,0);
    const pixels=g.getImageData(0,0,480,480).data;
    const a=new Uint8Array(480*480);
    for(let i=0;i<a.length;i++)a[i]=pixels[i*4];
    relief.set(+key,a);
  }
}
function addDetail(canvas,bg,strength,control,surface){
  const c=surface(480),ctx=c.getContext('2d',{willReadFrequently:true});
  ctx.imageSmoothingQuality='high';
  ctx.drawImage(canvas,0,0,480,480);
  const img=ctx.getImageData(0,0,480,480);
  const maps=bg.sources.map(s=>relief.get(s.image));
  const blend=Array.from({length:480},(_,i)=>{
    const v=(i+.5)/96,k=Math.round(v),s=v-k;
    if(k>0&&k<5&&Math.abs(s)<.17){
      const f=(s+.17)/.34,t=f*f*(3-2*f);
      return [[k-1,1-t],[k,t]];
    }
    return [[Math.floor(v),1]];
  });
  for(let y=0;y<480;y++)for(let x=0;x<480;x++){
    const j=480*y+x;
    let a=0;
    for(const [u,m] of blend[y])for(const [v,n] of blend[x]){
      const k=bg.tiles[u*5+v];
      a+=m*n*(maps[(k+(control?1:0))%4][j]-128);
    }
    for(let k=0;k<3;k++)img.data[j*4+k]+=a*strength/1.4;
  }
  ctx.putImageData(img,0,0);
  return c;
}
