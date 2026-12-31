import test from "node:test";
import assert from "node:assert/strict";
import {render, visibility} from "../docs/renderer.mjs";
import {build,plan} from "../docs/generator/index.mjs";

const colour = (bytes,x,y)=>[...bytes.slice((y*256+x)*4,(y*256+x)*4+3)];
const rect = (parent,depth,x,y,r,b,base) => ({
  parent,depth,outline:[x,y,r,y,r,b,x,b],tilt:false,tone:{base},
});
function demo() {
  return {
    groups:{page:{pivot:[128,128]},arrow:{pivot:[128,128],parent:"page"},point:{pivot:[184,128],parent:"arrow"}},
    surfaces:{
      red:rect("point",2,184,120,204,136,[210,50,40]),
      paper:rect("page",1,-1,-1,257,257,[255,250,230]),
    },
  };
}

test("depth beats JSON order, descendants rotate around an ancestor",async()=>{
  const scene = demo();
  const a = await render(scene,256);
  scene.groups.arrow.turn_deg = 90;
  const b = await render(scene,256);
  assert.deepEqual(colour(a.bytes,196,128),[210,50,40]);
  assert.deepEqual(colour(b.bytes,196,128),[255,250,230]);
  assert.deepEqual(colour(b.bytes,128,60),[210,50,40]);
});

test("invalid edits fail instead of leaving uncovered rays or ambiguous depth",()=>{
  const scene = demo();
  scene.surfaces.red.depth = 1;
  assert.throws(()=>visibility(scene,256),/depth/);
  scene.surfaces.red.depth = 2;
  scene.groups.arrow.parent = "point";
  assert.throws(()=>visibility(scene,256),/circular/);
  delete scene.groups.arrow.parent;
  delete scene.surfaces.paper;
  assert.throws(()=>visibility(scene,256),/background/);
});

test("repainting lighthouse bands changes only samples owned by those bands",async()=>{
  const make = color=>build(plan("A "+color+" lighthouse on the right and a boat on the left",2));
  const a = make("red"), b = make("blue");
  const left = await render(a,256), right = await render(b,256);
  assert.deepEqual((await render(a,256)).bytes,left.bytes);
  const {ids} = visibility(a,256);
  assert.deepEqual(ids,visibility(b,256).ids);
  const allowed = new Set(Object.entries(a.surfaces).filter(([name,obj])=>
    JSON.stringify(obj.tone)!==JSON.stringify(b.surfaces[name].tone)).map(([,o])=>o.depth));
  assert.equal(allowed.size,6);
  let changed=0;
  for (let i=0; i<left.bytes.length; i+=4) {
    if (left.bytes[i]===right.bytes[i] && left.bytes[i+1]===right.bytes[i+1] && left.bytes[i+2]===right.bytes[i+2]) continue;
    const j=Math.floor(i/1024)*1024+(i%1024)/2;
    assert.ok([0,1,512,513].some(d=>allowed.has(ids[j+d])));
    changed++;
  }
  assert.ok(changed>0);
});
