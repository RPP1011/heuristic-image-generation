import {Part,scene} from "../../../docs/generator/draw.mjs";

export function photoScene({words,programs,size,background},word,variant="full") {
  if (!words.includes(word)) throw Error("Choose a word in programs.json");
  const {root,parts} = programs[word][variant];
  const result = scene();
  const scale = 256/size;
  new Part(result,"ground").rect(-1,-1,257,257,background);
  for (const [i,part] of [root,...parts].entries()) {
    const origin = part.pivot.map(q => q*scale);
    const group = new Part(result,i ? "part_"+i : "subject",origin,scale,false,part.parent ?? "world");
    const tone = f => part.rgb.map((q,j) => q+f*part.down[j]);
    group.shape(part.path,tone(-0.5),{to:tone(0.5),grain:2.5,name:"color"});
  }
  return result;
}
