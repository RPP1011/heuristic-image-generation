// Only JSON crosses the rendering boundary. RGB and localization masks are
// read separately by the evaluator. Alpha records majority sample ownership.
import {readFileSync} from "node:fs";
import {once} from "node:events";
import {render,visibility} from "../../docs/renderer.mjs";

const size = 160;
const root = process.argv[2]==="frames" ? "cache/inverse_frames/" : "cache/inverse_probe/";
const manifest = JSON.parse(readFileSync(root+"index.json"));

async function emit(scene) {
  const {bytes} = await render(scene,size);
  const {ids} = visibility(scene,size);
  for (let y=0;y<size;y++) for (let x=0;x<size;x++) {
    const i = y*4*size+x*2;
    const hits = (ids[i]>1)+(ids[i+1]>1)+(ids[i+2*size]>1)+(ids[i+2*size+1]>1);
    bytes[4*(y*size+x)+3] = hits>=2 ? 255 : 0;
  }
  if (!process.stdout.write(bytes)) await once(process.stdout,"drain");
}

for (const {id,word} of manifest) {
  const scene = JSON.parse(readFileSync(root+id+"-"+word+".json"));
  const {ground_color,subject_color} = scene.surfaces;
  if (ground_color?.depth!==1 || subject_color?.depth!==2) throw Error("Missing base surfaces");
  await emit({...scene,surfaces:{ground_color,subject_color}});
  await emit(scene);
}
