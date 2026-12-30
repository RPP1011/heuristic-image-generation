// Training uses the surface of a hidden third view only for the regression target.
const fs=require('fs'), rules=require('./rules.js')();
const geometry=JSON.parse(fs.readFileSync('geometry.json'));
const programs=JSON.parse(fs.readFileSync('glyphs.json')).programs;
function features(s){
  const c=Buffer.from(s.colors,'base64'),q=Buffer.from(s.stream,'base64');
  const cells=Array.from({length:256},(_,i)=>{
    const x=i%16,y=i>>4;
    const rgb=[c[3*i],c[3*i+1],c[3*i+2]];
    const lum=(rgb[0]+2*rgb[1]+rgb[2])/4;
    const a=q[3*(81+x+17*y)+1],b=q[3*(370+2*x+66*y)+1];
    return [lum,Math.log(1+a),Math.log(1+b)];
  });
  return cells;
}
const field=Object.fromEntries(Object.entries(programs).map(([k,r])=>[k,features(r)]));
function loss(a,r){
  let cost=0,n=0;
  for(let v=0;v<4;v++)for(let u=0;u<4;u++){
    const x=r.x+u,y=r.y+v;
    if(!(a.mask[y]>>x&1))continue;
    const i=x+y*16,j=i+16*r.dy+r.dx;
    const [L,A,B]=field[a.key][i],[l,b,c]=field[r.key][j];
    cost+=Math.abs(L-l)/64+.6*Math.abs(A-b)+.45*Math.abs(B-c);
    n++;
  }
  return cost/Math.max(1,n);
}
const samples=[];
for(const [name,refs] of Object.entries(geometry))for(const a of refs){
  const bag=rules.proposals(a,refs.filter(b=>b!==a));
  for(const [i,rows] of bag.entries()){
    if(rows[0].f[8]<.1875)continue;
    const costs=rows.map(r=>loss(a,r));
    const mean=costs.reduce((a,b)=>a+b)/costs.length;
    const scale=Math.max(.2,Math.sqrt(costs.reduce((a,b)=>a+(b-mean)**2,0)/costs.length));
    for(let j=0;j<rows.length;j++){
      const r=rows[j];
      samples.push([name,a.key,i,r.key,r.dx,r.dy,costs[j],(costs[j]-mean)/scale,...r.f]);
    }
  }
}
fs.writeFileSync('observations.json',JSON.stringify(samples));
console.log(samples.length,'candidate regions');
