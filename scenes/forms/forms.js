// Bilinear inverse maps in normalized texture coordinates.
function formModel(bank,colors,raster=null){
  function unit(key,salt){
    let x=(key^Math.imul(salt,0x9e3779b9))>>>0;
    x=Math.imul(x^(x>>>16),0x7feb352d);
    x=Math.imul(x^(x>>>15),0x846ca68b);
    return ((x^(x>>>16))>>>0)/4294967296;
  }
  function field(record,z){
    const g=record.grids;
    const f=Float64Array.from(g[0],(a,j)=>z.reduce((v,w,k)=>v+w*g[k+1][j],.76*a)/2048);
    // Bound slopes in each inverse-map cell. For a bilinear function its two
    // partials lie between the corresponding corner differences.
    let max=0;
    for(let y=0;y<11;y++)for(let x=0;x<11;x++)for(let i=0;i<2;i++){
      const j=2*(x+12*y)+i;
      const dx=Math.max(Math.abs(f[j]-f[j+2]),Math.abs(f[j+24]-f[j+26]));
      const dy=Math.max(Math.abs(f[j]-f[j+24]),Math.abs(f[j+2]-f[j+26]));
      max=Math.max(max,11*(dx+dy));
    }
    const factor=Math.min(1,.86/Math.max(max,.00001));
    return {grid:f.map(a=>a*factor),factor};
  }
  function apply(plan,mode='morph',adjust={}){
    if(!['previous','cutout','morph','graphic','mask'].includes(mode))throw Error('Unknown method');
    plan.appearance=mode;
    if(mode==='previous')return plan;
    let first=true;
    for(const o of plan.objects){
      if(o.pose)continue;
      const edit=first?adjust:{};
      first=false;
      const records=bank[o.name];
      if(!records?.length)throw Error('Missing shape '+o.name);
      const view=edit.view??Math.floor(unit(o.key,89)*records.length);
      const src=records[view],flip=unit(o.key,101)<.5;
      const z=Array.from({length:5},(_,i)=>edit.z?.[i]??(unit(o.key,215+i)+unit(o.key,419+i)-1)*2.2);
      const {factor}=field(src,z);
      const [x,y,w,h]=o.box,ratio=src.ratio;
      const W=Math.min(w,h*ratio),H=W/ratio;
      o.initialBox=o.box;
      o.box=[x+(w-W)/2,y+h-H,W,H];
      if(plan.links.some(e=>e.t===plan.objects.indexOf(o)&&e.r==='hold'))o.box[1]=y+(h-H)/2;
      o.ids=[src.id];
      o.form={mode,view,z,flip,factor,training:src.neighbors.length,variance:src.variance};
    }
    return plan;
  }
  function sample(grid,x,y,i,stride,n){
    x=Math.min(n-1,Math.max(0,x));y=Math.min(n-1,Math.max(0,y));
    const a=Math.min(n-2,Math.floor(x)),b=Math.min(n-2,Math.floor(y));
    const j=(a+n*b)*stride+i,k=j+n*stride,s=x-a,t=y-b;
    return (grid[j]*(1-s)+grid[j+stride]*s)*(1-t)+(grid[k]*(1-s)+grid[k+stride]*s)*t;
  }
  async function layer(plan,index){
    const o=plan.objects[index],{mode,view,z,flip}=o.form;
    const src=bank[o.name][view],{grid}=field(src,z);

    const canvas=document.createElement('canvas');canvas.width=canvas.height=256;
    const ctx=canvas.getContext('2d',{willReadFrequently:true});
    if(raster)await raster(ctx,plan,index,src);
    else{
      const img=new Image();img.src='data:image/webp;base64,'+src.texture;await img.decode();
      ctx.drawImage(img,0,0);
    }
    const original=ctx.getImageData(0,0,256,256).data;
    const out=ctx.createImageData(256,256),pixels=out.data;
    const color=colors[o.color],ink=[27,42,55];
    let mass=0,intersection=0,union=0,mse=0,common=0;
    for(let y=0;y<256;y++)for(let x=0;x<256;x++){
      const k=(y*256+x)*4,X=11*x/255,Y=11*y/255;
      const u=mode==='cutout'?x:x+255*sample(grid,X,Y,0,2,12);
      const v=mode==='cutout'?y:y+255*sample(grid,X,Y,1,2,12);
      const alpha=sample(original,u,v,3,4,256);
      const a=alpha>=128,b=original[k+3]>=128;
      if(a||b)union++;
      if(a&&b)intersection++;
      if(alpha<2)continue;
      mass+=alpha;
      const r=sample(original,u,v,0,4,256),g=sample(original,u,v,1,4,256),blue=sample(original,u,v,2,4,256);
      const L=.299*r+.587*g+.114*blue;
      const rgb=[r,g,blue];
      pixels[k+3]=alpha;
      for(let j=0;j<3;j++){
        let c=rgb[j];
        if(color)c=color[j]+(L-128)*.68;
        if(mode==='mask')c=(color||ink)[j];
        if(mode==='graphic'){
          const tone=Math.round(L/45)*45;
          c=(color?color[j]+(tone-128)*.68:tone+(c-L)*.85)*.91+[13,15,16][j];
        }
        pixels[k+j]=c;
        if(a&&b){mse+=(pixels[k+j]-original[k+j])**2;common++}
      }
    }
    if(mode==='graphic'){
      const before=pixels.slice();
      for(let y=2;y<254;y++)for(let x=2;x<254;x++){
        const k=(256*y+x)*4;
        if(!before[k+3])continue;
        let edge=0;
        for(const step of [4,-4,1024,-1024]){
          if(before[k+2*step+3]<128)edge=1;
          else if(Math.abs(before[k+step+1]-before[k+1])>42)edge=Math.max(edge,.36);
        }
        for(let j=0;j<3;j++)pixels[k+j]=ink[j]*edge+before[k+j]*(1-edge);
      }
    }
    o.form.source_iou=intersection/Math.max(1,union);
    if(!raster)o.form.source_rmse=Math.sqrt(mse/Math.max(1,common));
    o.form.coverage=mass/(255*256*256);
    ctx.putImageData(out,0,0);
    if(flip){
      const mirror=document.createElement('canvas');mirror.width=mirror.height=256;
      const c=mirror.getContext('2d');c.translate(256,0);c.scale(-1,1);c.drawImage(canvas,0,0);
      return {canvas:mirror,args:placement(o.box)};
    }
    return {canvas,args:placement(o.box)};
  }
  function placement([x,y,w,h]){
    return [x-w*.08/.84,y-h*.08/.84,w/.84,h/.84];
  }
  return {apply,layer,field};
}
if(typeof module!=='undefined')module.exports=formModel;
