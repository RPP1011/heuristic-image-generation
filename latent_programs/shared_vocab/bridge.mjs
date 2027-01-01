// Stateless JSON boundary. Python uses the exact planner and expander shipped in the browser.
import { readFileSync } from "node:fs";
import { vocabulary } from "../../docs/generator/vocabulary.mjs";
import { roles, resolveEntity } from "../../docs/generator/entities.mjs";
import { render, visibility } from "../../docs/renderer.mjs";

const data=JSON.parse(readFileSync(process.argv[2]));
const engine=vocabulary(data);
const request=JSON.parse(readFileSync(0,"utf8"));
const send=x=>process.stdout.write(JSON.stringify(x)+"\n");
if(request.mode==="plan") send(engine.plan(request.prompt,request.seed,request.planner));
else if(request.mode==="expand") send(engine.expand(request.latent));
else if(request.mode==="describe") send(engine.describe(request.latent));
else if(request.mode==="roles") send(roles);
else if(request.mode==="resolve") send(resolveEntity(engine.describe(request.latent).entities,request.selector));
else if(request.mode==="edit") send(engine.edit(request.latent,request.selector,request.changes));
else if(request.mode==="index") {
  const size=request.size;
  for(const row of request.rows) {
    const p=engine.expand({vocabulary:data.version,background:[245,243,234],instances:[row]});
    const {ids}=visibility(p,size);
    const {bytes}=await render(p,size);
    for(let i=0;i<size*size;i++) {
      const j=4*Math.floor(i/size)*size+(i%size)*2;
      bytes[4*i+3]=[0,1,size*2,size*2+1].filter(k=>ids[j+k]>1).length*255/4;
    }
    send(Buffer.from(bytes).toString("base64"));
  }
} else throw Error("Unknown operation");
