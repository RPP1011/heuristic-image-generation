// A local view is reusable geometry. Project into the enclosing screen before
// visibility, without rendering any intermediate image.
import { checkRole } from "./entities.mjs";

const check=ok=>{if(!ok) throw Error("Invalid embedded view");};
const dict=x=>x && typeof x==="object" && !Array.isArray(x);
const coord=x=>Number.isInteger(x) && x>=0 && x<=256;
const corners=([x,y,r,b])=>[[x,y],[r,y],[r,b],[x,b]];

// Homography from the unit square to a convex display in rest coordinates.
function camera(outline) {
  check(outline.length===8);
  const [x,y,r,t,u,v,l,b]=outline;
  const p=[[x,y],[r,t],[u,v],[l,b]];
  check(p.every(([a,c],i)=>{
    const [d,e]=p[(i+1)%4],[f,g]=p[(i+2)%4];
    return (d-a)*(g-c)>(e-c)*(f-a);
  }));
  const a=r-u,c=t-v,d=l-u,e=b-v,det=a*e-d*c;
  const dx=x-r+u-l,dy=y-t+v-b;
  const g=(dx*e-d*dy)/det,h=(a*dy-dx*c)/det;
  return ([s,k])=>{
    const w=1+g*s+h*k;
    return [(x+(r-x+g*r)*s+(l-x+h*l)*k)/w,
            (y+(t-y+g*t)*s+(b-y+h*b)*k)/w];
  };
}

function clip(points,bounds) {
  for(const [i,limit] of bounds.entries()) {
    if(!points.length) return [];
    const axis=i%2, sign=i<2?1:-1, out=[];
    let a=points.at(-1),u=sign*(a[axis]-limit);
    for(const b of points) {
      const v=sign*(b[axis]-limit);
      if((u<0)!==(v<0)) out.push(a.map((x,j)=>x+(b[j]-x)*u/(u-v)));
      if(v>=0) out.push(b);
      a=b;u=v;
    }
    points=out;
  }
  return points;
}

export function viewCompiler(views={},forms,regions,bindings) {
  check(dict(views) && Object.keys(views).length<=32);
  const used=new Set();
  let count=0;
  function attach(piece,index,root) {
    if(piece.view===undefined) {check(piece.offsets===undefined);return;}
    const project=camera(piece.outline), offsets=piece.offsets??{};
    check(dict(offsets));
    const remaining=new Set(Object.keys(offsets));
    function visit(name,parent,slot,box,bounds,stack) {
      check(typeof name==="string" && /^[a-z][a-z0-9_]{0,31}$/.test(name) && Object.hasOwn(views,name));
      check(stack.length<6 && !stack.includes(name));
      const entries=views[name];
      check(Array.isArray(entries)&&entries.length>0&&entries.length<=32);
      used.add(name);
      for(const [i,item] of entries.entries()) {
        check(++count<=256 && dict(item) && Object.keys(item).every(k=>["box","form","role","outline","view"].includes(k)));
        const {form,box:local,outline,role,view}=item;
        check(typeof form==="string" && Object.hasOwn(forms,form));
        checkRole("content",role);
        check(Array.isArray(local)&&local.length===4&&local.every(coord)&&local[0]<local[2]&&local[1]<local[3]);
        const key=slot?slot+"."+(i+1):String(i+1);
        const delta=Object.hasOwn(offsets,key)?offsets[key]:[0,0];
        check(Array.isArray(delta)&&delta.length===2&&delta.every(n=>Number.isInteger(n)&&Math.abs(n)<=256));
        remaining.delete(key);
        const rect=local.map((v,j)=>{
          const k=j%2;
          return box[k]+(v+delta[k])*(box[k+2]-box[k])/256;
        });
        const cropped=rect.map((v,j)=>j<2?Math.max(bounds[j],v):Math.min(bounds[j],v));
        let pts=corners(rect);
        if(outline!==undefined) {
          check(view===undefined && Array.isArray(outline)&&outline.length>=6&&outline.length<=24&&outline.length%2===0&&outline.every(coord));
          pts=Array.from({length:outline.length/2},(_,n)=>[0,1].map(j=>
            rect[j]+outline[n*2+j]*(rect[j+2]-rect[j])/256));
        }
        const visible=cropped[0]<cropped[2] && cropped[1]<cropped[3];
        const shape=visible?clip(pts,bounds).map(project).flat():[];
        let group=null;
        if(shape.length>=6) {
          group=regions.length;
          regions.push({parent,outline:shape,base:forms[form]});
        }
        // Keep a clipped occurrence addressable so a later edit can undo the move.
        const prefix="piece_"+(index+1);
        bindings?.push({kind:"content",index,slot:key,id:prefix+"."+key,
          parent:slot?prefix+"."+slot:prefix,role:role??null,
          path:["structure","views",name,i],roots:group===null?[]:["environment."+group]});
        if(view!==undefined) visit(view,group,key,rect,cropped,[...stack,name]);
      }
    }
    visit(piece.view,root,"",[0,0,1,1],[0,0,1,1],[]);
    check(!remaining.size);
  }
  return {attach,finish:()=>check(used.size===Object.keys(views).length)};
}
