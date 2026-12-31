// Companion implementation of field.py. The sole decoder input is tokens.
const {edge,tie,obs,env,steps,basis,atoms,gains,book} = weights;
const even = x => Math.abs(x % 1) === .5 ? 2*Math.round(x/2) : Math.round(x);
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const fieldLength=128*128, smallLength=16*16;
const links=new Int32Array(fieldLength*4), strength=new Float64Array(fieldLength*4);
const mass=new Float64Array(smallLength);
for(let i=0;i<fieldLength;i++){
  const a=clamp(((i%128)+.5)/8-.5,0,15), b=clamp(((i>>7)+.5)/8-.5,0,15);
  for(let j=0;j<4;j++){
    const x=Math.floor(a)+(j&1),y=Math.floor(b)+(j>>1),k=4*i+j;
    links[k]=Math.min(y,15)*16+Math.min(x,15);
    strength[k]=(1-Math.abs(a-x))*(1-Math.abs(b-y));
    mass[links[k]]+=strength[k];
  }
}
function observations(nodes){
  const sum=new Float64Array(fieldLength*3), count=new Int32Array(fieldLength);
  for(const n of nodes){
    const t=n.angle*Math.PI/180, cs=Math.cos(t),sn=Math.sin(t);
    const w=n.width/100,h=n.height/100, nx=Math.max(2,Math.ceil(w*2)),ny=Math.max(2,Math.ceil(h*2));
    for(const p of n.points)for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){
      const a=(x+.5)*4/nx-2,b=(y+.5)*4/ny-2, u=(p[0]+a)*w,v=(p[1]+b)*h;
      const col=Math.floor((u*cs-v*sn+n.x)/2),row=Math.floor((u*sn+v*cs+n.y)/2);
      if(col<0||col>=128||row<0||row>=128)continue;
      const i=row*128+col,g=basis[p[3]*4+(b>=0?2:0)+(a>=0?1:0)];
      count[i]++;
      for(let j=0;j<3;j++)sum[i*3+j]+=even((p[4+j]+g*p[7+j])*256);
    }
  }
  return {sum,count};
}
function solve(problem){
  const {count,sum}=observations(problem.nodes), prior=problem.ambient.flat(2).map(v=>v/256);
  const h=Float64Array.from(prior),back=new Float64Array(h.length);
  let v=new Float64Array(fieldLength*3).fill(15.5), next=new Float64Array(v.length);
  for(let step=0;step<steps;step++){
    back.fill(0);
    for(let i=0;i<fieldLength;i++){
      const l=i%128?3:0,r=i%128===127?0:3,t=i<128?0:384,b=i>=fieldLength-128?0:384;
      const inv=1/(obs*count[i]+4*edge+tie);
      for(let c=0;c<3;c++){
        const k=i*3+c;
        let e=0;
        for(let j=i*4;j<i*4+4;j++)e+=strength[j]*h[3*links[j]+c];
        next[k]=(obs*sum[k]/256+edge*(v[k-l]+v[k+r]+v[k-t]+v[k+b])+tie*e)*inv;
        for(let j=i*4;j<i*4+4;j++)back[3*links[j]+c]+=strength[j]*next[k];
      }
    }
    for(let j=0;j<h.length;j++)h[j]=(env*prior[j]+tie*back[j])/(env+tie*mass[Math.floor(j/3)]);
    [v,next]=[next,v];
  }
  return v;
}
function infer(problem){
  const x=solve(problem),tokens=[];
  for(let y=0;y<64;y++){
    const row=[];
    for(let u=0;u<64;u++){
      const i=(y*128+u)*6,sites=[i,i+3,i+384,i+387],dc=[0,0,0];
      for(const k of sites)for(let c=0;c<3;c++)dc[c]+=x[k+c]/4;
      const d=sites.map(k=>((x[k]-dc[0])+(x[k+1]-dc[1])+(x[k+2]-dc[2]))/3);
      let winner=0,best=-Infinity;
      for(let k=0;k<256;k++){
        const j=k*4;
        const s=(d[0]*atoms[j]+d[1]*atoms[j+1]+d[2]*atoms[j+2]+d[3]*atoms[j+3])*(255/31/4);
        if(s>best){winner=k;best=s}
      }
      let amp=0;
      while(amp<15&&2*best>=gains[amp]+gains[amp+1])amp++;
      row.push([...dc.map(v=>clamp(even(v),0,31)),winner,amp]);
    }
    tokens.push(row);
  }
  return {tokens};
}
function decode({tokens}){
  const pixels=new Uint8ClampedArray(256*256*4);
  for(let row=0;row<64;row++)for(let col=0;col<64;col++){
    const p=tokens[row][col];
    for(let j=0;j<16;j++){
      const loc=4*((4*row+(j>>2))*256+col*4+(j&3));
      const d=Math.fround(gains[p[4]]*book[p[3]*16+j]);
      for(let c=0;c<3;c++)pixels[loc+c]=Math.fround(Math.fround(p[c]*Math.fround(255/31))+d);
      pixels[loc+3]=255;
    }
  }
  return new ImageData(pixels,256,256);
}
