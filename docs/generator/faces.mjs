// Each subdivision cuts the parent once. No per-image contour points or
// material samples enter this code. The high direction bit is edge polarity.
const dot=([x,y],[u,v])=>x*u+y*v;
const axis=k=>[Math.cos(Math.PI*k/16),Math.sin(Math.PI*k/16)].map(x=>Math.round(x*1e7)/1e7);
function clip(points,n,offset,side) {
  const result=[];
  let a=points.at(-1),u=side*(dot(a,n)-offset);
  for(const b of points) {
    const v=side*(dot(b,n)-offset);
    if((u<0)!==(v<0)) result.push(a.map((x,i)=>x+(b[i]-x)*u/(u-v)));
    if(v<0) result.push(b);
    a=b;u=v;
  }
  return result;
}

export function partition(s,emit) {
  const check=b=>{if(!b)throw Error("Invalid structural partition");};
  const int=(x,a,b)=>Number.isInteger(x) && x>=a && x<=b;
  const {view,cuts,faces}=s;
  check(Array.isArray(view)&&view.length===2&&view.every(v=>int(v,1,256))&&Math.max(...view)===256);
  check(Array.isArray(cuts)&&cuts.length>0&&cuts.length<=255&&Array.isArray(faces)&&faces.length>0&&faces.length<=256);
  const [w,h]=view,x=(256-w)/2,y=(256-h)/2;
  const cells=new Map([[1,{points:[[x,y],[x+w,y],[x+w,y+h],[x,y+h]],tone:155}]]);
  const needed=new Set();
  for(const face of faces) {
    check(face&&typeof face==="object"&&!Array.isArray(face)&&Object.keys(face).every(k=>k==="cell"||k==="shift"));
    check(int(face.cell,2,4095));
    for(let i=face.cell>>1;i;i>>=1) needed.add(i);
    if(face.shift!==undefined)check(Array.isArray(face.shift)&&face.shift.length===2&&face.shift.every(v=>int(v,-256,256)&&v%4===0));
  }
  for(const cut of cuts) {
    check(Array.isArray(cut)&&cut.length===3);
    const [id,k,step]=cut;
    check(cells.has(id)&&needed.delete(id)&&int(k,0,31)&&int(step,1,31));
    const {points,tone}=cells.get(id);
    cells.delete(id);
    const n=axis(k%16),d=points.map(p=>dot(p,n)),a=Math.min(...d),b=Math.max(...d);
    const offset=a+(b-a)*step/32;
    for(const side of [1,-1]) {
      const polygon=clip(points,n,offset,side);
      check(polygon.length>=3);
      const value=tone+side*(k>=16?1:-1)*Math.max(14,40-5*Math.floor(Math.log2(id)));
      cells.set(id*2+(side<0?1:0),{points:polygon,tone:Math.max(42,Math.min(223,value))});
    }
  }
  check(!needed.size);
  for (const [index,face] of faces.entries()) {
    check(cells.has(face.cell));
    const {points,tone}=cells.get(face.cell);
    cells.delete(face.cell);
    emit(index,{outline:points.flat(),base:[tone-5,tone,tone+4],shift:face.shift??[0,0]});
  }
}
