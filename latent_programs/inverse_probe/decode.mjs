// Read [subject index, counterclockwise degrees, scale percent, dx, dy] tuples.
// Return RGBA with geometry coverage in alpha for fitting and scoring only.
import {readFileSync} from "node:fs";
import {once} from "node:events";
import {photoScene} from "../partfirst/photos/scene.mjs";
import {render,visibility} from "../../docs/renderer.mjs";

const bank = JSON.parse(readFileSync("run/partfirst/photos/programs.json"));
const n = bank.size;
for (const [index, turn_deg, scale, dx, dy] of JSON.parse(readFileSync(0,"utf8"))) {
  const scene = photoScene(bank,bank.words[index]);
  scene.groups.placement = {parent:"world",pivot:[128,128],turn_deg,scale:scale/100,shift:[dx,dy]};
  scene.groups.subject.parent = "placement";
  if (process.argv.includes("--scene")) {
    console.log(JSON.stringify(scene));
    continue;
  }
  const {bytes} = await render(scene,n);
  const {ids} = visibility(scene,n);
  for (let i=0; i<n*n; i++) {
    const j = Math.floor(i/n)*4*n+2*(i%n);
    const hits = (ids[j]>1)+(ids[j+1]>1)+(ids[j+2*n]>1)+(ids[j+2*n+1]>1);
    bytes[4*i+3] = hits>=2 ? 255 : 0;
  }
  if (!process.stdout.write(bytes)) await once(process.stdout,"drain");
}
