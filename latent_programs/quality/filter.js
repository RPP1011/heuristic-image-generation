function correct(rgb,n,readout){
  if(readout===undefined)return rgb;
  if(readout!=='phase5')throw Error('Unknown readout');
  const dest=rgb.slice(),gray=new Uint8Array(n*n);
  for(let i=0;i<gray.length;i++)gray[i]=(rgb[4*i]+2*rgb[4*i+1]+rgb[4*i+2])>>2;
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    let lo=255,hi=0;
    for(let a=Math.max(0,y-1);a<=Math.min(n-1,y+1);a++){
      for(let b=Math.max(0,x-1);b<=Math.min(n-1,x+1);b++){
        const v=gray[a*n+b];lo=Math.min(lo,v);hi=Math.max(hi,v);
      }
    }
    const delta=hi-lo;
    const kernel=filters[y%4][x%4][delta<8?0:delta<24?1:delta<64?2:3];
    let dr=0,dg=0,db=0,k=0;
    for(let dy=-2;dy<=2;dy++){
      const line=clamp(y+dy,0,n-1)*n;
      for(let dx=-2;dx<=2;dx++){
        const j=4*(line+clamp(x+dx,0,n-1)),w=kernel[k++];
        dr+=w*rgb[j];dg+=w*rgb[j+1];db+=w*rgb[j+2];
      }
    }
    const i=4*(y*n+x);
    dest[i]+=Math.floor((dr+2048)/4096);
    dest[i+1]+=Math.floor((dg+2048)/4096);
    dest[i+2]+=Math.floor((db+2048)/4096);
  }
  return dest;
}
$('correction').onchange=()=>{
  historyStep();
  if($('correction').checked)z.readout='phase5';
  else delete z.readout;
  draw();
};
