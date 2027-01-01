// Browser and Node decoder. No training inputs, gallery or pose cache.
export const trials = [[0,0],[120,72],[-84,116],[-120,-72],[84,-116]];

export function unpack(bytes) {
  let pos=0;
  const require=ok=>{if (!ok) throw Error("Invalid PB01 bank at "+pos)};
  function u(){require(pos<bytes.length);return bytes[pos++]}
  function s(){const v=u();return v>127?v-256:v}
  const many=(n,fn)=>Array.from({length:n},fn);
  const str=n=>String.fromCharCode(...many(n,u));
  require(str(4)==="PB01");
  const count=u(), size=u();
  const primitives=many(count,()=>[[0,0],...many(7,()=>[s(),s()]),[0,0]]);
  const words=many(size,()=>{
    const name=str(u()), n=u(), m=u();
    const parts=many(n,()=>{
      const start=[u(),u()];
      let prev=0;
      const segments=many(u(),()=>{
        const end=u(), to=[u(),u()], id=u();
        require(id<count && end>prev && end<=63);
        prev=end;
        return {end,to,id};
      });
      require(prev===63);
      return {start,segments,modes:many(2,()=>many(4,s))};
    });
    const contacts=many(m,()=>{
      const i=u(), a=u(), j=u(), b=u();
      require(i<n && j<n && i!==j && a<64 && b<64);
      return [i,a,j,b];
    });
    return {name,parts,contacts};
  });
  require(pos===bytes.length && new Set(words.map(w=>w.name)).size===size);
  return {primitives,words};
}

// A three-byte recipe refers to one fixed version of the bank.
export function recipe(bank,name,x,y) {
  const i=bank.words.findIndex(w=>w.name===name);
  if(i<0 || ![x,y].every(v=>Number.isInteger(v) && Math.abs(v)<=127))
    throw Error("Expected a known noun and two signed integers in [-127,127]");
  return Uint8Array.of(i,x&255,y&255);
}

export function expand(bank,part) {
  const points=[part.start.slice()];
  for (const {end,to,id} of part.segments){
    const [x,y]=points.at(-1), dx=to[0]-x, dy=to[1]-y;
    const n=end-points.length+1, shape=bank.primitives[id];
    for(let k=1;k<n;k++) {
      const t=k/n, j=Math.floor(8*t);
      const [a,b]=shape[j].map((v,l)=>(v+(shape[j+1][l]-v)*(8*t-j))/128);
      points.push([x+dx*(t+a)-dy*b,y+dy*(t+a)+dx*b]);
    }
    points.push(to.slice());
  }
  return points;
}

function move(points,[dx,dy,turn,logScale]){
  const x=points.reduce((s,p)=>s+p[0],0)/64, y=points.reduce((s,p)=>s+p[1],0)/64;
  const r=turn*Math.PI/180, scale=Math.exp(logScale/100);
  const a=scale*Math.cos(r), b=scale*Math.sin(r);
  return points.map(([u,v])=>[x+dx+a*(u-x)-b*(v-y),y+dy+b*(u-x)+a*(v-y)]);
}

// Project relative motion onto the learned contact graph. Bind displacement
// rather than absolute position, preserving the exact original neutral gaps.
function bind(base,posed,contacts){
  const dist=base.map(path=>{
    const arc=[0];
    for(let j=1;j<64;j++)arc.push(arc.at(-1)+Math.hypot(path[j][0]-path[j-1][0],path[j][1]-path[j-1][1]));
    return arc;
  });
  const falloff=(i,k)=>{
    const path=base[i], arc=dist[i], len=arc[63];
    const loop=path[0].every((v,j)=>v===path[63][j]);
    return arc.map(value=>{
      const d=Math.abs(value-arc[k]);
      return Math.exp(-Math.min(d,loop?len-d:d)/Math.max(6,Math.min(36,.32*len)));
    });
  };
  const kernels=contacts.map(([i,a,j,b])=>[falloff(i,a),falloff(j,b)]);
  for(let iter=0;iter<8;iter++){
    contacts.forEach(([i,a,j,b],idx)=>{
      const [f,g]=kernels[idx];
      for(let v=0;v<2;v++){
        const h=((posed[i][a][v]-base[i][a][v])-(posed[j][b][v]-base[j][b][v]))*.5;
        for (let k=0;k<64;k++) {
          posed[i][k][v]-=h*f[k];
          posed[j][k][v]+=h*g[k];
        }
      }
    });
  }
}

export function decode(bank,z,{signs,contacts=true}={}){
  const entry=bank.words[z[0]];
  if(!entry || z.length!==3 || z[1]===128 || z[2]===128) throw Error("Invalid pose code");
  const [,a,b]=Int8Array.from(z);
  const base=entry.parts.map(p=>expand(bank,p));
  const transforms=entry.parts.map(({modes:[u,v]},i)=>
    u.map((d,j)=>(a*d+b*v[j])/127*(signs?.[i]??1)));
  const points=base.map((path,i)=>move(path,transforms[i]));
  if(contacts && (a || b)) bind(base,points,entry.contacts);
  return {parts:points.map((points,i)=>({points,transform:transforms[i]}))};
}

// Keep all coordinates intact for measurement, only simplify for rasterization.
function simplify(p) {
  let peak=.45, split;
  const [x,y]=p[0], dx=p.at(-1)[0]-x, dy=p.at(-1)[1]-y;
  for(let k=1;k<p.length-1;k++){
    const a=p[k][0]-x,b=p[k][1]-y;
    const t=Math.min(1,Math.max(0,(a*dx+b*dy)/(dx*dx+dy*dy||1)));
    const d=Math.hypot(a-t*dx,b-t*dy);
    if(d>peak){peak=d;split=k}
  }
  return split===undefined?[p[0],p.at(-1)]:
    [...simplify(p.slice(0,split+1)).slice(0,-1),...simplify(p.slice(split))];
}

export function frame(program){
  const points=program.parts.flatMap(p=>p.points);
  const dims=[0,1].map(k=>points.map(p=>p[k]));
  const centers=dims.map(d=>(Math.min(...d)+Math.max(...d))/2);
  const scale=226/Math.max(1,...dims.map(d=>Math.max(...d)-Math.min(...d)));
  const map=p=>p.map((v,k)=>(v-centers[k])*scale+127.5);
  return {parts:program.parts.map(p=>({points:simplify(p.points.map(map))}))};
}
