import {unpack,recipe,decode,trials,frame} from "./model.mjs";
import {drawing} from "../partfirst/draw.mjs";
import {render} from "../../docs/renderer.mjs";

const $=id=>document.getElementById(id);
const raw=Uint8Array.from(atob($("packed").textContent),c=>c.charCodeAt(0));
const bank=unpack(raw);
const split=JSON.parse($("split").textContent);
const names=bank.words.map(w=>w.name).sort();
const use=bank.primitives.map((_,id)=>bank.words.filter(w=>w.parts.some(p=>p.segments.some(s=>s.id===id))));
const current=()=>bank.words.find(w=>w.name===$("subject").value);
const state=()=>recipe(bank,current().name,+$("a").value,+$("b").value);
const build=(z,highlight=-1)=>drawing(frame(decode(bank,z)),{ink:i=>i===highlight?"d55128":"122c30"});
const hex=z=>Array.from(z,n=>n.toString(16).padStart(2,"0")).join(" ").toUpperCase();
const title=n=>n[0].toUpperCase()+n.slice(1);
const inspect=$("inspect");
let epoch=0;

async function paint(canvas,p,n){
  const {bytes}=await render(p,n);
  canvas.width=canvas.height=n;
  canvas.getContext("2d").putImageData(new ImageData(bytes,n,n),0,0);
}

function update(){
  const z=state(), [,a,b]=Int8Array.from(z);
  $("ax").textContent=a;
  $("bx").textContent=b;
  $("hex").textContent=hex(z);
  $("explain").textContent="Subject "+z[0]+" · A "+a+" · B "+b+" · signed values in steps of 1/127";
  for(const [i,button] of [...$("shots").children].entries())
    button.setAttribute("aria-pressed",String(a===trials[i][0] && b===trials[i][1]));
  const slot=inspect.open?+$("parts").value:-1;
  if(slot>=0){
    const part=current().parts[slot];
    const ids=[...new Set(part.segments.map(s=>s.id))];
    const common=ids.reduce((best,id)=>use[id].length>use[best].length?id:best);
    $("note").textContent="Orange marks this path. Its "+part.segments.length+" segments reference "+
      ids.length+" distinct curve IDs. Curve "+common+" appears in "+use[common].length+
      " subjects. Transforms below precede contact correction.";
    const tr=decode(bank,z).parts[slot].transform.map(v=>+v.toFixed(3));
    $("data").textContent=JSON.stringify({
      pose:Array.from(Int8Array.from(z)),
      pathIndex:slot, shift:tr.slice(0,2), clockwiseDegrees:tr[2], logScalePercent:tr[3],
      start:part.start, modes:part.modes,
      segments:part.segments.map(s=>[s.id,s.end,...s.to]),
      contacts:current().contacts.filter(([i,,j])=>i===slot||j===slot),
      sharedCurve:common, offsets:bank.primitives[common].slice(1,-1)
    },(k,v)=>Array.isArray(v)?JSON.stringify(v):v,2).replace(/"(\[.*?\])"/g,"$1");
  }
  const stamp=++epoch;
  requestAnimationFrame(()=>{
    if(stamp===epoch)paint($("art"),build(z,slot),512);
  });
}
function controls([a,b]){
  $("a").value=a;
  $("b").value=b;
  update();
}
function select(name,axes=trials[0]){
  $("subject").value=name;
  const item=current();
  $("info").textContent=item.parts.length+(split.includes(name)?" sections · automatic cuts":" paths · pen strokes")+
     " · "+item.contacts.length+" contacts";
  $("parts").replaceChildren(...item.parts.map((p,i)=>new Option("Path "+(i+1),i)));
  $("shots").replaceChildren();
  trials.forEach(([a,b],i)=>{
    const button=document.createElement("button");
    const canvas=document.createElement("canvas");
    button.append(canvas,i?"Mix "+i:"Neutral");
    button.onclick=()=>controls([a,b]);
    button.title="A "+a+", B "+b;
    $("shots").append(button);
    paint(canvas,build(recipe(bank,name,a,b)),144);
  });
  controls(axes);
}
function download(blob,name){
  const link=document.createElement("a");
  link.href=URL.createObjectURL(blob);
  link.download=name;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),30000);
}
function save(data,name){
  download(new Blob([data],{type:"application/octet-stream"}),name);
}
const filename=()=>current().name+"-"+hex(state()).replaceAll(" ","");
$("stats").textContent=bank.words.length+" subjects · "+bank.primitives.length+" curves · "+raw.length.toLocaleString("en-US")+" B";
$("subject").replaceChildren(...names.map(n=>new Option(title(n),n)));
$("subject").onchange=()=>select($("subject").value);
$("prev").onclick=()=>select(names[(names.indexOf(current().name)+names.length-1)%names.length]);
$("next").onclick=()=>select(names[(names.indexOf(current().name)+1)%names.length]);
$("parts").onchange=inspect.ontoggle=$("a").oninput=$("b").oninput=update;
$("bank").onclick=()=>save(raw,"curves.pb01");
$("save").onclick=()=>save(state(),filename()+".pose");
$("load").onclick=()=>$("file").click();
$("file").onchange=async e=>{
  const file=e.target.files[0];
  e.target.value="";
  if(!file)return;
  if(file.size===3){
    const z=new Uint8Array(await file.arrayBuffer());
    if(z[0]<bank.words.length && z[1]!==128 && z[2]!==128){
      select(bank.words[z[0]].name,Int8Array.from(z).slice(1));
      return;
    }
  }
  alert("Choose a three-byte pose saved with this model.");
};
$("scene").onclick=()=>download(new Blob([JSON.stringify(build(state()))],{type:"application/json"}),filename()+".json");
$("png").onclick=async ()=>{
  const canvas=document.createElement("canvas"), name=filename()+".png";
  await paint(canvas,build(state()),1024);
  canvas.toBlob(blob=>download(blob,name));
};
select("crab",trials[1]);
