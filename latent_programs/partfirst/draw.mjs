// All geometry lives in the inspectable program. No input drawings are loaded.
import { Part, scene } from "../../docs/generator/draw.mjs";

export function drawing(program, {ink="000000", paper="ffffff", width=4, offset=[0,0], scale=1}={}) {
  const p=scene();
  new Part(p,"background").rect(-1,-1,257,257,paper);
  new Part(p,"subject",[128,128]);
  p.groups.subject.scale=scale;
  p.groups.subject.shift=offset;
  for (const [i,part] of program.parts.entries()) {
    const {points}=part;
    if (!points.length) throw Error("Missing path");
    const x=points.reduce((a,v)=>a+v[0],0)/points.length;
    const y=points.reduce((a,v)=>a+v[1],0)/points.length;
    const a=new Part(p,"part_"+(i+1),[x,y],1,false,"subject");
    const color=typeof ink==="function"?ink(i):ink;
    for(let j=0;j<points.length;j++){
      const [u,v]=points[j];
      if(!Number.isFinite(u+v)) throw Error("Invalid coordinates");
      if(j){
        const [m,n]=points[j-1];
        if(u!==m || v!==n) a.stroke(m-x,n-y,u-x,v-y,width,color);
      }
      a.shape(Array.from({length:8},(_,k)=>{
        const t=k*Math.PI/4;
        return [u-x+width*Math.cos(t)/2,v-y+width*Math.sin(t)/2];
      }),color);
    }
  }
  return p;
}
