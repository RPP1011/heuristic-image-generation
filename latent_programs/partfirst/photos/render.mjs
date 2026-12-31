// Node bridge for the shared surface renderer. Only inferred geometry and
// material values determine the picture. The name is never a drawing rule.
import {readFileSync} from "node:fs";
import {once} from "node:events";
import {Part,scene} from "../../../docs/generator/draw.mjs";
import {render,visibility} from "../../../docs/renderer.mjs";

const {size,background,words,programs}=JSON.parse(readFileSync("run/partfirst/photos/programs.json"));
const k=256/size;

function draw(program, repeatedOnly) {
  const p=scene();
  new Part(p,"ground").rect(-1,-1,257,257,background);
  function region(v,name) {
    const a=new Part(p,name,v.pivot.map(i=>i*k),k,false,v.parent??(name==="subject"?"world":"subject"));
    const light=v.rgb.map((x,i)=>x-v.down[i]/2);
    const shade=v.rgb.map((x,i)=>x+v.down[i]/2);
    a.shape(v.path,light,{to:shade,grain:2.5,name:"color"});
  }
  region(program.root,"subject");
  program.parts.forEach((v,i)=>{ if (!repeatedOnly || v.support>1) region(v,"part_"+(i+1)); });
  return p;
}

for (const id of words) {
  for (const method of ["full","average","alone","repeated"]) {
    const p=draw(programs[id][method==="repeated"?"full":method],method==="repeated");
    const {bytes}=await render(p,size);
    const {ids}=visibility(p,size);
    for (let i=0;i<size*size;i++) {
      const j=Math.floor(i/size)*4*size+2*(i%size);
      const hits=(ids[j]>1)+(ids[j+1]>1)+(ids[j+2*size]>1)+(ids[j+2*size+1]>1);
      bytes[i*4+3]=hits>=2 ? 255 : 0;
    }
    if(!process.stdout.write(bytes)) await once(process.stdout,"drain");
  }
}
