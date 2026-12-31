import { drawing } from "./draw.mjs";
import { photoScene } from "./photos/scene.mjs";
import { render, visibility } from "../../docs/renderer.mjs";

const $=id=>document.getElementById(id);
const database=JSON.parse($("data").textContent);
const descriptions={
  consensus:["Consensus","Nine other drawings vote","A central drawing selects nine neighbors, then drops out. Matching curves across the nine determines the new outline."],
  pixels:["Anchored","One layout, many curves","One drawing supplies the layout. Curves from other images vote on where each line belongs. The matcher only sees pixels."],
  strokes:["Pen strokes","Matching pen movements","The artist’s pen lifts define strokes. The best matching strokes from five or six drawings combine into each path."],
  unaligned:["No alignment","Vote without matching","The same nine drawings vote in their original positions after whole-image reflection. Gaps and extra branches often appear."],
  full:["Matched","Regions across photos","The program combines matching color regions from different photos. One observed layout stays central. Some regions have no match."],
  alone:["One pose","One selected layout","This control keeps the vectorized shapes from a single selected photograph. No cross-photo pooling occurs."],
  average:["Average first","Averaging before parts","This control averages the estimated foregrounds before extracting regions. Backgrounds and poses often blend together."],
};
let photos=false,method="consensus",word,program,p,drag,selected="",generation=0;
const art=$("art");
const toImage=async (canvas,scene,n)=>{
  const {bytes}=await render(scene,n);
  canvas.width=canvas.height=n;
  canvas.getContext("2d").putImageData(new ImageData(bytes,n,n),0,0);
};
function create(key){
  return photos?photoScene(database.photos,word,key):drawing(database[key][word]);
}
function redraw(){
  // Highlight only the selected group, keeping the export unmodified.
  const view=selected?structuredClone(p):p;
  if(selected) for(const s of Object.values(view.surfaces)) if(s.parent===selected){
    s.tone={base:[230,82,21]};s.tilt=false;
  }
  return toImage(art,view,drag?384:640);
}
function choose(part){
  selected=part;
  $("parts").value=part;
  let text="Select a part to highlight it and inspect the evidence behind it.";
  if(part){
    const d=program.parts[Number(part.slice(5))-1];
    if(photos){
      text=method==="full" ? "Support in "+d.support+" observation"+(d.support===1?"":"s")+". Attached to "+d.parent.replace("_"," ")+"." :
        "This is a control region. The generator did not match it across photographs.";
    } else{
      text=d.sources.length+" contributing drawings out of 48. Training IDs "+d.sources.join(", ")+".";
    }
  }
  $("evidence").textContent=text;
  redraw();
}
function selectMethod(key){
  drag=null;
  method=key;
  program=photos?database.photos.programs[word][key]:database[key][word];
  p=create(key);
  $("method").textContent=descriptions[key][1];
  $("how").textContent=descriptions[key][2];
  for(const b of $("options").children) b.setAttribute("aria-pressed",b.dataset.name===key);
  $("parts").replaceChildren(new Option("All "+program.parts.length+" components",""));
  program.parts.forEach((part,i)=>{
    const k="part_"+(i+1);
    $("parts").add(new Option((photos?"Region ":"Curve ")+(i+1),k));
  });
  choose("");
}
function selectWord(){
  generation++;
  word=$("word").value;
  $("count").textContent=($("word").selectedIndex+1)+" of "+$("word").length;
  art.setAttribute("aria-label",word+" — drag a component to move it");
  selectMethod(method);
  const run=generation;
  for(const b of $("options").children){
    const canvas=b.querySelector("canvas");
    setTimeout(()=>{if(run===generation)toImage(canvas,create(b.dataset.name),124);},0);
  }
}
function switchMode(usePhotos){
  photos=usePhotos;
  $("sketch").setAttribute("aria-pressed",!photos);
  $("photo").setAttribute("aria-pressed",photos);
  const names=photos?database.photos.words:Object.keys(database.consensus);
  const keys=photos?["full","alone","average"]:["consensus","pixels","strokes","unaligned"];
  method=keys[0];
  $("word").replaceChildren(...[...names].sort().map(k=>new Option(k,k)));
  $("word").value=names.includes(word)?word:photos?"train":"elephant";
  $("options").replaceChildren(...keys.map(key=>{
    const b=document.createElement("button");
    b.dataset.name=key;
    const thumb=document.createElement("canvas");
    thumb.width=thumb.height=124;
    b.append(thumb,descriptions[key][0]);
    b.onclick=()=>selectMethod(key);
    return b;
  }));
  selectWord();
}
$("prev").onclick=()=>{const a=$("word");a.selectedIndex=(a.selectedIndex+a.length-1)%a.length;selectWord();};
$("next").onclick=()=>{const a=$("word");a.selectedIndex=(a.selectedIndex+1)%a.length;selectWord();};
$("word").onchange=selectWord;
$("sketch").onclick=()=>switchMode(false);
$("photo").onclick=()=>switchMode(true);
$("reset").onclick=()=>selectMethod(method);
$("parts").onchange=e=>choose(e.target.value);

const point=e=>{
  const b=art.getBoundingClientRect();
  return [(e.clientX-b.left)*256/b.width,(e.clientY-b.top)*256/b.height];
};
function hit(x,y){
  // Use the same visibility function as the renderer for overlap and nested transforms.
  const {ids}=visibility(p,128);
  const names=[null,...Object.values(p.surfaces).sort((a,b)=>a.depth-b.depth).map(s=>s.parent)];
  let best=7,found="";
  for(let j=Math.max(0,Math.floor(y)-7);j<=Math.min(255,y+7);j++){
    for(let i=Math.max(0,Math.floor(x)-7);i<=Math.min(255,x+7);i++){
      const name=names[ids[j*256+i]],d=Math.hypot(x-i-.5,y-j-.5);
      if(d<best && name?.startsWith("part_")){best=d;found=name;}
    }
  }
  return found;
}
art.onpointerdown=e=>{
  const [x,y]=point(e),name=hit(x,y);
  if(name){
    art.setPointerCapture(e.pointerId);
    drag={x,y,shift:[...p.groups[name].shift]};
  }
  choose(name);
};
art.onpointermove=e=>{
  if(!drag || !selected)return;
  const [x,y]=point(e);
  p.groups[selected].shift=[Math.round(drag.shift[0]+x-drag.x),Math.round(drag.shift[1]+y-drag.y)];
  redraw();
};
art.onlostpointercapture=()=>{drag=null;redraw();};
art.onkeydown=e=>{
  const v={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
  if(selected && v){e.preventDefault();v.forEach((n,i)=>p.groups[selected].shift[i]+=n);redraw();}
};
function download(blob,name){
  const a=document.createElement("a");
  a.href=URL.createObjectURL(blob);
  a.download=word+"-"+method+"."+name;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),10000);
}
$("json").onclick=()=>download(new Blob([JSON.stringify(p,null,2)],{type:"application/json"}),"json");
$("png").onclick=async ()=>{
  const canvas=document.createElement("canvas");
  await toImage(canvas,p,1024);
  canvas.toBlob(blob=>download(blob,"png"));
};
switchMode(false);
