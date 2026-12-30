// Three-way quilting in the undeformed coordinate system. Only masks guide registration.
function quiltRenderer(bank,registered,colors,photos=null,customMix=null){
  const N=256;
  async function decode(data,type,width){
    const img=new Image();
    img.src='data:image/'+type+';base64,'+data;await img.decode();
    const c=document.createElement('canvas');c.width=width;c.height=N;
    const ctx=c.getContext('2d',{willReadFrequently:true});
    ctx.drawImage(img,0,0,width,N);
    return Array.from({length:width/N},(_,i)=>ctx.getImageData(i*N,0,N,N).data);
  }
  async function inputs(src,name,view,indices){
    const alpha=(await decode(src.alpha,'png',N))[0];
    const tiles=[null];
    if(indices.some(x=>x>0))tiles.push(...await decode(registered[src.id].strip,'webp',3*N));
    if(indices.includes(0)){
      if(!photos||photos[name][view].id!==src.id)throw Error('Anchor photo unavailable');
      tiles[0]=(await decode(photos[name][view].texture,'webp',N))[0];
    }
    return {alpha,tiles};
  }
  // Shift each channel toward the three-way mean, preserving local contrast.
  function normalize(tiles,mask){
    const means=tiles.map(t=>{
      let count=0,v=[0,0,0];
      for(let i=0;i<t.length;i+=4)if(mask[i+3]===255){
        count++;for(let k=0;k<3;k++)v[k]+=t[i+k]
      }
      return v.map(x=>x/Math.max(count,1))
    });
    return tiles.map((t,j)=>{
      const delta=means[j].map((m,k)=>.85*((means[0][k]+means[1][k]+means[2][k])/3-m));
      const data=t.slice();
      for(let i=0;i<t.length;i+=4)for(let k=0;k<3;k++)data[i+k]+=delta[k];
      return data;
    });
  }
  function seams(tiles,mask,axis,optimize){
    const at=axis==='x'?(x,y)=>4*(x+N*y):(x,y)=>4*(y+N*x);
    const mass=new Float64Array(N);
    for(let x=0;x<N;x++){
      for(let y=0;y<N;y++)mass[x]+=mask[at(x,y)+3];
      if(x)mass[x]+=mass[x-1];
    }
    const cut=q=>mass.findIndex(v=>v>=mass[N-1]*q);
    return [0,1].map(j=>{
      const q=(j+1)/3,center=cut(q);
      if(!optimize)return Array(N).fill(center);
      const lo=cut(q-.085),hi=cut(q+.085);
      const prev=new Float64Array(N),next=new Float64Array(N);
      const parent=new Int16Array(N*N);
      for(let y=0;y<N;y++){
        for(let x=lo;x<=hi;x++){
          let b=x;
          for(let u=Math.max(lo,x-1);u<=Math.min(hi,x+1);u++){
            if(prev[u]+3*Math.abs(x-u)<prev[b]+3*Math.abs(x-b))b=u;
          }
          const k=at(x,y);
          let diff=0;
          for(let c=0;c<3;c++)diff+=Math.abs(tiles[j][k+c]-tiles[j+1][k+c]);
          next[x]=prev[b]+3*Math.abs(x-b)+.4*Math.abs(x-center)+diff*mask[k+3]/255;
          parent[y*N+x]=b;
        }
        prev.set(next);
      }
      let b=lo;
      for(let x=lo+1;x<=hi;x++)if(prev[x]<prev[b])b=x;
      const line=Array(N);
      for(let y=N-1;y>=0;y--){line[y]=b;b=parent[y*N+b]}
      return line;
    })
  }
  // Normalized box filtering with the same anchor mask at every scale.
  // Work in floating point until recombination, to retain signed differences.
  function multiscale(mask,tiles,show){
    const W=N+1, area=W*W;
    const sat=new Float64Array(area),out=mask.slice();
    function integral(tile,channel){
      for(let y=1;y<W;y++){
        let row=0;
        for(let x=1;x<W;x++){
          const k=4*((y-1)*N+x-1);
          row+=mask[k+3]*(tile?tile[k+channel]:1);
          sat[y*W+x]=sat[(y-1)*W+x]+row;
        }
      }
    }
    function box(x,y,r){
      const a=Math.max(0,x-r),b=Math.min(N,x+r+1),c=W*Math.max(0,y-r),d=W*Math.min(N,y+r+1);
      return sat[d+b]-sat[d+a]-sat[c+b]+sat[c+a]
    }
    const coarse=new Float32Array(N*N),mid=coarse.slice();
    integral(null,0);
    for(let y=0;y<N;y++)for(let x=0;x<N;x++){
      coarse[y*N+x]=1/Math.max(1,box(x,y,8));
      mid[y*N+x]=1/Math.max(1,box(x,y,2))
    }
    const weights=[[.72,.14,.14],[.58,.55,.25],[.42,.38,.70]];
    for(let c=0;c<3;c++){
      const result=new Float32Array(N*N);
      for(let j=0;j<3;j++){
        integral(tiles[j],c);
        for(let y=0;y<N;y++)for(let x=0;x<N;x++){
          const i=y*N+x,k=i*4;
          if(!mask[k+3])continue;
          const l=box(x,y,8)*coarse[i],m=box(x,y,2)*mid[i];
          result[i]+=l*weights[0][j]+(m-l)*weights[1][j]+(tiles[j][k+c]-m)*weights[2][j];
        }
      }
      for(let i=0;i<result.length;i++)if(mask[4*i+3])out[4*i+c]=result[i];
    }
    return {data:out,shares:null,weights};
  }
  function mix(mask,selected,mode,axis,show=false){
    if(mode==='transfer'&&customMix)return customMix(mask,selected);
    const data=mask.slice(),shares=selected.map(()=>0);
    const tiles=selected.length===1?selected:normalize(selected,mask);
    if(mode==='scale')return multiscale(mask,tiles,show);
    const lines=tiles.length===1||mode==='mean'||mode==='average'?null:seams(tiles,mask,axis,mode!=='strips');
    const pigment=[[239,120,62],[27,165,151],[118,105,226]];
    const smooth=v=>v<=-3?0:v>=3?1:(v+3)/6;
    let total=0;
    for(let y=0;y<N;y++)for(let x=0;x<N;x++){
      const i=4*(x+y*N),a=data[i+3];
      if(!a)continue;
      let w;
      if(tiles.length===1)w=[1];
      else if(!lines)w=[1/3,1/3,1/3];
      else{
        const u=axis==='x'?x:y,v=axis==='x'?y:x;
        const l=smooth(u-lines[0][v]),r=smooth(u-lines[1][v]);
        w=[1-l,l-r,r];
      }
      total+=a;
      for(let j=0;j<w.length;j++)shares[j]+=w[j]*a;
      for(let k=0;k<3;k++){
        let sum=0;
        for(let j=0;j<w.length;j++)sum+=w[j]*(show?pigment[j][k]:tiles[j][i+k]);
        data[i+k]=sum;
      }
    }
    return {data,shares:shares.map(x=>x/total),lines}
  }
  function config(src,key,mode,edit={}){
    const match=registered[src.id].matches;
    const variants={photo:[0],nearest:[1],mean:[0,1,2],strips:[0,1,2],quilt:[0,1,2],foreign:[1,2,3],scale:[1,2,3],transfer:[1,2,3],average:[1,2,3]};
    const indices=variants[mode]?.slice();
    if(!indices)throw Error('Unknown variant');
    const axis=edit.axis||((key>>>9)&1?'x':'y');
    if(indices.length===3&&mode!=='scale'&&mode!=='transfer'){
      const rotate=edit.order??((key>>>11)%3);
      indices.push(...indices.splice(0,rotate));
      if(key&8)indices.reverse();
    }
    const ids=indices.map(j=>j===0?src.id:match[j-1].source);
    return {anchor:src.id,indices,ids,axis,show:!!edit.show}
  }
  function apply(plan,mode='foreign',edit={}){
    forms.apply(plan,'morph',edit);plan.rendering=mode;
    let first=true;
    for(const o of plan.objects){
      if(!o.form)continue;
      const src=bank[o.name][o.form.view];
      o.quilt=config(src,o.key,mode,first?edit:{});
      o.ids=[...new Set([src.id,...o.quilt.ids])];
      if(o.quilt.show)o.color=null;
      first=false;
    }
    return plan;
  }
  async function raster(c,plan,i,src){
    const o=plan.objects[i],q=o.quilt;
    const {alpha,tiles}=await inputs(src,o.name,o.form.view,q.indices);
    const out=mix(alpha,q.indices.map(j=>tiles[j]),plan.rendering,q.axis,q.show);
    q.shares=out.shares;
    if(out.lines)q.seams=out.lines;
    if(out.weights)q.weights=out.weights;
    c.putImageData(new ImageData(out.data,N,N),0,0);
  }
  const forms=formModel(bank,colors,raster);
  return {apply,layer:forms.layer,inputs,mix,config};
}
if(typeof module!=='undefined')module.exports=quiltRenderer;
