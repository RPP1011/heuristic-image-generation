// Ordinal structure and color are separate. There is no spatial RGB donor in this renderer.
function mapClarity(plan,bank,style,warp,choice){
  plan.clarity={style,warp,choice};
  if(style==='anchor')return;
  for(const o of plan.objects){
    if(!o.photo)continue;
    const f=o.photo,group=bank.ranks[o.category][f.view];
    const index=choice<0?(o.key>>>4)%3:choice;
    const donors=[(index+1)%3,(index+2)%3];
    const weight=style==='self'?[1,0]:[.15+.7*f.t,.85-.7*f.t];
    const color=style==='self'?[index,index]:donors;
    const structure=group[index],a=group[color[0]].palette,b=group[color[1]].palette;
    const table=a.map((rgb,j)=>rgb.map((x,c)=>Math.round(weight[0]*x+weight[1]*b[j][c])));
    // Separate Y from the two chromatic degrees of freedom in each brightness quantile.
    if(style==='chroma'||style==='luma'){
      const Y=rgb=>.299*rgb[0]+.587*rgb[1]+.114*rgb[2];
      for(let j=0;j<32;j++){
        const a=structure.palette[j],b=table[j];
        const [l,c]=style==='chroma'?[a,b]:[b,a];
        const offset=Y(l)-Y(c);
        table[j]=c.map(v=>Math.round(Math.max(0,Math.min(255,v+offset))));
      }
    }
    const ratio=Math.exp((1-warp)*Math.log(structure.ratio)+warp*Math.log(f.ratio));
    o.ordinal={index,color,weight,table,ratio,warp,grid:structure.grid,source:f.sources[index].image,
      colors:color.map(k=>f.sources[k].image),tint:f.tint};
  }
}
function ordinalLayer(c,o,bank){
  const q=o.ordinal,field=atob(bank.ranks[o.category][o.photo.view][q.index].field);
  const g=c.getContext('2d'),small=document.createElement('canvas');
  const n=192;small.width=n;small.height=n;
  const ctx=small.getContext('2d'),pixels=ctx.createImageData(n,n),d=pixels.data;
  const clamp=(x,l,h)=>Math.max(l,Math.min(h,x));
  const paint=q.tint?.slice(1).match(/../g).map(a=>parseInt(a,16));
  const table=Array.from({length:256},(_,i)=>{
    const t=clamp((i-1)/254*32-.5,0,31),j=Math.floor(t);
    const rgb=q.table[j].map((v,k)=>v+(q.table[Math.min(31,j+1)][k]-v)*(t-j));
    if(!paint)return rgb;
    const l=.299*rgb[0]+.587*rgb[1]+.114*rgb[2];
    const strength=o.regions.strength*.92;
    return rgb.map((v,k)=>{
      const pigment=l<128?paint[k]*l/128:paint[k]+(255-paint[k])*(l-128)/127;
      return v+strength*(pigment-v);
    });
  });
  const axis=Array.from({length:n},(_,i)=>{
    const x=(i+.5)*128/n-.5,t=clamp((i+.5)*9/n-.5,0,7.99999),j=t|0;
    return [x,j,t-j];
  });
  for(let row=0;row<n;row++){
    const [y,iy,v]=axis[row];
    for(let col=0;col<n;col++){
      const [x,ix,u]=axis[col],k=2*(iy*9+ix),z=q.grid;
      const delta=j=>((1-u)*((1-v)*z[j]+v*z[j+18])+u*((1-v)*z[j+2]+v*z[j+20]))*q.warp/8;
      const sx=x+delta(k),sy=y+delta(k+1),xx=Math.floor(sx),yy=Math.floor(sy);
      if(xx<0||yy<0||xx>=127||yy>=127)continue;
      const a=sx-xx,b=sy-yy,h=128*yy+xx;
      let coverage=0;
      const dest=4*(n*row+col);
      for(let p=0;p<4;p++){
        const code=field.charCodeAt(h+(p&1)+(p>>1)*128);
        if(!code)continue;
        const w=((p&1)?a:1-a)*((p&2)?b:1-b);
        if(!w)continue;
        const rgb=table[code];
        for(let ch=0;ch<3;ch++)d[dest+ch]=(coverage*d[dest+ch]+w*rgb[ch])/(coverage+w);
        coverage+=w;
      }
      d[dest+3]=255*coverage;
    }
  }
  ctx.putImageData(pixels,0,0);
  const f=o.photo,w=528*Math.min(1,q.ratio),h=528*Math.min(1,1/q.ratio);
  g.save();g.translate(320,320);g.rotate(f.theta);g.scale(f.flip?-1:1,1);
  g.drawImage(small,-w/2,-h/2,w,h);g.restore();
  return c;
}

// Diagnostic view. Keep the probes and translations computed for the complete scene.
function isolate(g,all,plan,dx,dy){
  const s=plan.inspect;
  if(!s||s.mode==='scene'||!all.length)return all;
  let shown=all.filter(a=>s.names.includes(a.o.name));
  if(!shown.length)throw Error('Choose an existing layer');
  if(s.mode==='solo'||s.mode==='bare')return shown;
  g.save();g.fillStyle='#bcbcbc';g.fillRect(0,0,1024,1024);g.restore();
  if(s.mode==='plain')return shown;
  const extent=a=>(a.box[2]-a.box[0])*(a.box[3]-a.box[1]);
  const item=shown.slice().sort((a,b)=>extent(b)-extent(a))[0];
  if(s.mode!=='one'){
    const [l,t,r,b]=item.box;
    const z=s.mode==='large'?640/Math.max(r-l,b-t,1):1;
    g.translate(512,512);g.scale(z,z);g.translate(-(l+r)/2-dx,-(t+b)/2-dy);
  }
  return [item];
}
