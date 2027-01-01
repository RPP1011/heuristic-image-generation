// Score frozen unseen subject pairs. Targets never enter the planner.
import {readFileSync,writeFileSync} from "node:fs";
import {visibility} from "../../docs/renderer.mjs";
import {vocabulary} from "../../docs/generator/vocabulary.mjs";
import {predictRelation} from "../../docs/generator/refinement.mjs";
const lib=vocabulary(JSON.parse(readFileSync("../docs/vocabulary.json")));
const novel=readFileSync("run/relation_trials.jsonl","utf8").trim().split("\n").map(x=>JSON.parse(x)).filter(t=>t.split==="novel");
const modes=["baseline","single","iterative","adaptive"];
const samples=[];
const vec=([a,b])=>[0,1].map(i=>(a.position[i]-b.position[i])*2/(a.size+b.size)).map((v,i)=>i?v:Math.abs(v)).concat(Math.log(a.size/b.size));
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
for(const {image,a,b,bridge,target} of novel){
  if(!lib.contains(a) || !lib.contains(b)) continue;
  const prompt=[a,bridge,b].join(" ");
  const result={image,a,b,bridge,target,prior:predictRelation(a,b,bridge).mean,visible:{}};
  let failed=false;
  for(const mode of modes){
    const spec=lib.plan(prompt,2,mode);
    if(spec.latent.instances.length!==2 || spec.explicit.subjects.length!==2 ||
        spec.explicit.subjects[0].alias!==a || spec.explicit.subjects[1].alias!==b){failed=true;break;}
    const order=spec.refinement?.order??(spec.explicit.relation==="on"?[1,0]:[0,1]);
    result[mode]=vec(order.map(i=>spec.latent.instances[i]));
    const latent={...spec.latent};
    delete latent.environment;
    const back=lib.expand({...latent,instances:latent.instances.slice(0,1)});
    const end=Object.keys(back.surfaces).length;
    const count=p=>visibility(p,64).ids.reduce((n,k)=>n+(k>1 && k<=end),0);
    result.visible[mode]=count(lib.expand(latent))/Math.max(1,count(back));
    if(mode==="iterative") result.steps=spec.refinement.steps.map(s=>s.loss);
    if(mode==="adaptive") result.searched=spec.refinement.search;
  }
  if(!failed) samples.push(result);
}
const mae={};
for(const m of [...modes,"prior"]) mae[m]=[0,1,2].map(i=>mean(samples.map(v=>Math.abs(v.target[i]-v[m][i]))));
const summary={novel:novel.length,supported:novel.filter(t=>lib.contains(t.a)&&lib.contains(t.b)).length,
  parsed:samples.length,pairs:new Set(samples.map(r=>r.a+"|"+r.b)).size,images:new Set(samples.map(r=>r.image)).size,mae,
  mostlyHidden:Object.fromEntries(modes.map(m=>[m,samples.filter(s=>s.visible[m]<.5).length])),
  searched:samples.filter(s=>s.searched).length,
  scoreReduced:samples.filter(r=>r.steps.at(-1)<r.steps[1]).length};
console.log(summary);
writeFileSync(process.argv[2],JSON.stringify({summary,samples},null,2)+"\n");
