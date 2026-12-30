// Run the synchronous plan only, before any drawing or pixel contact pass.
const fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('frame_studio.html','utf8').split('<script>').at(-1).split('const $=id=>')[0];
const context=vm.createContext({atob,console});
const model=vm.runInContext(source+`
  const engine=createEngine(db.parts),solver=planner(db.model,engine);
  const rig=poseControl(db.atlas,solver),land=environment(db.world);
  frameModel(db,engine,solver,rig,land)`,context);
const rows=JSON.parse(fs.readFileSync(0,'utf8'));
const plans=rows.map(([text,seed])=>{
  const out={};
  for(const mode of ['joint','roles','layout','frames']){
    const p=model.run(text,seed,mode);
    out[mode]=p.objects.map(o=>[o.name,...o.box.map(x=>Math.round(x*1000)/1000)]);
  }
  return out;
});
process.stdout.write(JSON.stringify(plans));
