// JS companion to program.py and codec.encode. The catalog is constant.
// No image enters this function. The input is one axis and its bound colors.
function compileScene(p) {
  const {center_px:[cx,cy],slope,width_change,span_px}=p.axis;
  const knots=p.section, last=knots.length-1, shadow=p.shade;
  const f=Math.fround, clamp=(v,lo,hi)=>Math.min(hi,Math.max(lo,v));
  function value(k,t,c,dim) {
    const base=knots[k], drift=base.rgb_change||[0,0,0];
    return base.rgb[c]+t*drift[c]-(shadow && shadow.on.includes(base.name)?dim:0);
  }
  const tokens=[];
  for(let r=0;r<64;r++) {
    let row=[];
    for(let col=0;col<64;col++) {
      const mean=[0,0,0], gray=new Float32Array(16);
      for(let j=0;j<16;j++){
        const dx=4*col+(j%4)+.5-cx, t=dx/span_px;
        const s=(4*r+(j>>2)+.5-cy-slope*dx)/Math.max(.35,1+t*width_change);
        let k=0;
        while(k<last-1 && knots[k+1].offset_px<s)k++;
        const a=knots[k].offset_px,b=knots[k+1].offset_px;
        const u=clamp((s-a)/(b-a),0,1);
        let dim=0;
        if(shadow) dim=shadow.drop*clamp(Math.min(dx-shadow.interval_px[0],shadow.interval_px[1]-dx)/shadow.transition_px,0,1);
        for(let c=0;c<3;c++){
          let v=f(clamp(value(k,t,c,dim)*(1-u)+value(k+1,t,c,dim)*u,0,255));
          mean[c]=f(mean[c]+v);
          gray[j]+=v;
        }
        gray[j]=f(gray[j]/3);
      }
      let avg=0;
      for(let i=0;i<16;i+=4)avg+=gray[i]+gray[i+1]+gray[i+2]+gray[i+3];
      avg=f(avg/16);
      for(let i=0;i<16;i++)gray[i]-=avg;
      let peak=-Infinity,pattern=0;
      for(let z=0;z<256;z++){
        let sum=0;
        for(let j=0;j<16;j++)sum=f(sum+gray[j]*book[z*16+j]);
        if(sum>peak){pattern=z;peak=sum}
      }
      let gain=0;
      while(gain<15 && peak/16>=(gains[gain]+gains[gain+1])/2)gain++;
      row.push([...mean.map(v=>even(f(v/16*f(31/255)))),pattern,gain]);
    }
    tokens.push(row);
  }
  return {tokens};
}
