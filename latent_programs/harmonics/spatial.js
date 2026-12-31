// Add directional constraints and joint discrete token choice to the same field.
const {slopeTable,fullBasis,patterns,edges,coupling,tail}=weights;
const f32=Math.fround, neighborOffsets=[-1,1,-64,64];
function directional(values,n,c){
  const table=slopeTable[n], result=new Float64Array(n*n*c*3);
  const delta=new Float64Array(8*c), gray=new Float64Array(8), order=[0,3,5,1,6,2,4,7];
  const mirror=i=>i<0?1:i>=n?n-2:i;
  for(let i=0;i<n*n;i++){
    let power=0,j=0;
    const x=i%n,y=Math.floor(i/n);
    for(let b=-1;b<=1;b++)for(let a=-1;a<=1;a++){
      if(!a&&!b)continue;
      const k=mirror(y+b)*n+mirror(x+a);
      for(let l=0;l<c;l++)delta[j*c+l]=f32(values[k*c+l]-values[i*c+l]);
      gray[j]=c===1?delta[j]:f32(.299*delta[3*j]+.587*delta[3*j+1]+.114*delta[3*j+2]);
      power+=gray[j]*gray[j];j++;
    }
    const rms=f32(Math.sqrt(power/8)),vertical=Math.abs(gray[6]-gray[1])>Math.abs(gray[4]-gray[3]);
    const bin=(rms>2)+(rms>6)+(rms>14)+(rms>30)+(rms>55),row=table[bin];
    for(let d=0;d<3;d++)for(let l=0;l<c;l++){
      let sum=0;
      for(let j=0;j<8;j++){
        const k=vertical?order[j]:j, r=gray[k]/(3+rms);
        sum+=delta[k*c+l]*(row[j][d]+row[8+j][d]/(1+r*r));
      }
      const q=vertical&&d<2?1-d:d;
      result[i*c*3+q*c+l]=f32(sum);
    }
  }
  return result;
}
function expandMoments(values,n){
  const d=directional(values,n,3),next=new Float64Array(n*n*12);
  for(let i=0;i<n*n;i++)for(let c=0;c<3;c++){
    const a=values[i*3+c],x=d[9*i+c],y=d[9*i+3+c],z=d[9*i+6+c];
    const j=3*(Math.floor(i/n)*4*n+2*(i%n));
    next[j+c]=f32(a-x-y+z);next[j+3+c]=f32(a+x-y-z);
    next[j+6*n+c]=f32(a-x+y-z);next[j+6*n+3+c]=f32(a+x+y+z);
  }
  return next;
}
function solveExtended(p){
  const {count,sum}=observations(p.nodes),h0=Float64Array.from(p.ambient.flat(2),x=>x/256),h=h0.slice();
  const v0=expandMoments(expandMoments(h0.map(x=>f32(x*255/31)),32),64);
  const mean=new Float64Array(3072),parent=new Int32Array(16384);
  for(let i=0;i<16384;i++){
    const k=(i>>9)*32+((i%128)>>2);parent[i]=k;
    for(let j=0;j<3;j++)mean[k*3+j]+=v0[i*3+j]/16;
  }
  const fixed=sum.map((x,i)=>obs*x/256+tie*(v0[i]-mean[parent[Math.floor(i/3)]*3+i%3])*(31/255));
  let v=new Float64Array(49152).fill(15.5), next=new Float64Array(v.length);
  const back=new Float64Array(h.length);
  for(let step=0;step<steps;step++){
    back.fill(0);
    for(let i=0;i<16384;i++){
      const l=i%128?3:0,r=i%128===127?0:3,t=i<128?0:384,b=i>=16256?0:384;
      const inv=1/(obs*count[i]+4*edge+tie);
      for(let j=0;j<3;j++){
        const k=i*3+j, near=parent[i]*3+j;
        next[k]=(fixed[k]+edge*(v[k-l]+v[k+r]+v[k-t]+v[k+b])+tie*h[near])*inv;
        back[near]+=next[k];
      }
    }
    for(let j=0;j<h.length;j++)h[j]=(env/4*h0[j]+tie*back[j])/(env/4+16*tie);
    [v,next]=[next,v];
  }
  return v;
}
function measured(nodes,dc){
  const counts=new Int32Array(65536),sums=new Float64Array(65536);
  for(const n of nodes){
    const t=n.angle*Math.PI/180,cs=Math.cos(t),sn=Math.sin(t);
    const w=n.width/100,h=n.height/100,nx=Math.max(4,Math.ceil(w*4)),ny=Math.max(4,Math.ceil(h*4));
    for(const p of n.points)for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){
      const a=(x+.5)*4/nx-2,b=(y+.5)*4/ny-2,u=(p[0]+a)*w,v=(p[1]+b)*h;
      const col=Math.floor(u*cs-v*sn+n.x),row=Math.floor(u*sn+v*cs+n.y);
      if(col<0||col>=256||row<0||row>=256)continue;
      const i=((row>>1)*128+(col>>1))*4+2*(row%2)+col%2;
      const g=fullBasis[p[3]*16+Math.floor(b+2)*4+Math.floor(a+2)];
      sums[i]+=even(((p[4]+p[5]+p[6])/3+(p[7]+p[8]+p[9])/3*g)*256);counts[i]++;
    }
  }
  const gray=new Float64Array(16384);
  for(let i=0;i<gray.length;i++)gray[i]=f32((dc[i*3]+dc[i*3+1]+dc[i*3+2])/3*(255/31));
  const f=directional(gray,128,1);
  for(let i=0;i<16384;i++){
    const j=i*4;
    if(!counts[j]||!counts[j+1]||!counts[j+2]||!counts[j+3])continue;
    const a=sums[j]/counts[j],b=sums[j+1]/counts[j+1],c=sums[j+2]/counts[j+2],d=sums[j+3]/counts[j+3];
    const v=.75*(255/31/256/4);
    f[i*3]=.25*f[i*3]+v*(-a+b-c+d);f[i*3+1]=.25*f[i*3+1]+v*(-a-b+c+d);f[i*3+2]=.25*f[i*3+2]+v*(a-b-c+d);
  }
  return f;
}
function binOf(s){
  let b=0;while(b<15&&2*s>=gains[b]+gains[b+1])b++;return b;
}
function cooperate(grid,scores,side){
  const w=new Float64Array(4),bias=new Float64Array(4);
  for(let step=0;step<4;step++)for(let i=0;i<4096;i++){
    const x=i%64,y=i>>6;
    if((x+y)%2!==step%2)continue;
    const p=grid[i];
    for(let j=0;j<4;j++){
      if((j===0&&!x)||(j===1&&x===63)||(j===2&&!y)||(j===3&&y===63)){w[j]=bias[j]=0;continue}
      const k=i+neighborOffsets[j],q=grid[k];
      const d=side[i*4+j]-side[k*4+(j^1)],mean=(p[0]+p[1]+p[2]-q[0]-q[1]-q[2])/3*(255/31);
      w[j]=coupling/(1+(d/tail)**2);
      bias[j]=w[j]*(.5*d-mean+edges[q[3]*4+(j^1)]*gains[q[4]]);
    }
    let best=Infinity;
    for(let k=0;k<256;k++){
      let v=scores[i*256+k],r=1;
      for(let j=0;j<4;j++){
        const e=edges[k*4+j];v+=bias[j]*e;r+=w[j]*e*e;
      }
      const b=binOf(v/r),a=gains[b],cost=(r*a-2*v)*a;
      if(cost<best){best=cost;p[3]=k;p[4]=b}
    }
  }
}
function infer(p){
  if(p.method==='prior')return inferPrior(p);
  const x=p.ambient.length===16?solve(p):solveExtended(p),s=measured(p.nodes,x);
  const scores=new Float64Array(4096*256),m=new Float64Array(16),side=new Float64Array(16384);
  const grid=[];
  for(let i=0;i<4096;i++){
    const o=(i>>6)*256+(i%64)*2,sites=[o,o+1,o+128,o+129],dc=[0,0,0];
    for(const k of sites)for(let j=0;j<3;j++)dc[j]+=x[3*k+j]/4;
    const mid=(dc[0]+dc[1]+dc[2])/3*(255/31);
    for(let b=0;b<4;b++){
      const k=sites[b]*3;
      m[b*4]=((x[k]-dc[0])+(x[k+1]-dc[1])+(x[k+2]-dc[2]))/3*(255/31);
      for(let j=0;j<3;j++)m[4*b+1+j]=s[k+j];
    }
    side[4*i]=mid+(m[0]+m[8])/2;side[4*i+1]=mid+(m[4]+m[12])/2;
    side[4*i+2]=mid+(m[0]+m[4])/2;side[4*i+3]=mid+(m[8]+m[12])/2;
    let best=-Infinity,code=0;
    for(let j=0;j<256;j++){
      let v=0;
      for(let k=0;k<16;k++)v+=m[k]*patterns[j*16+k];
      scores[i*256+j]=v/4;
      if(v>best){best=v;code=j}
    }
    grid.push([...dc.map(v=>clamp(even(v),0,31)),code,binOf(best/4)]);
  }
  if(p.method==='linked')cooperate(grid,scores,side);
  return {tokens:Array.from({length:64},(_,i)=>grid.slice(64*i,64*i+64))};
}
