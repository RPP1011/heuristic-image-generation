// Paired measurements of the same visible material with and without its
// binding. The coordinates and interior mask are provided in both trials.
import {build, plan} from "../../docs/generator/index.mjs";
import {render, visibility} from "../../docs/renderer.mjs";

for (const subject of ["apple","teal mug","blue vase","tropical fish","rocket"]) {
  for (const seed of [2,17,83]) {
    const scene = build(plan("one striped "+subject,seed));
    const objects = Object.values(scene.surfaces).sort((a,b)=>a.depth-b.depth);
    const site = objects.find(o=>o.pattern);
    const index = objects.indexOf(site)+1;
    const {ids,materials} = visibility(scene,256);
    const {a,b,x,y} = materials[index];
    const [px,py] = scene.groups[site.parent].pivot;
    const truth = site.pattern;
    const on = (await render(scene,256)).bytes;
    delete site.pattern;
    const off = (await render(scene,256)).bytes;
    const samples = [];
    for (let row=0;row<256;row++) for (let col=0;col<256;col++) {
      const i = row*1024+2*col;
      if (![0,1,512,513].every(k=>ids[i+k]===index)) continue;
      const dx=col+.5-x, dy=row+.5-y;
      const j = 4*(row*256+col);
      const gray = rgb=>(rgb[j]+rgb[j+1]+rgb[j+2])/3;
      samples.push([a*dx-b*dy-px, b*dx+a*dy-py, gray(on),gray(off)]);
    }
    console.log(JSON.stringify({subject,seed,truth,samples}));
  }
}
