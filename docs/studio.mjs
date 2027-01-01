import { vocabulary } from "./generator/vocabulary.mjs";
import { subjects, inspectSubject } from "./mapping.mjs";
import { plan, build } from "./generator/index.mjs";
import { render } from "./renderer.mjs";
import { compose } from "./prompts.mjs";

const $ = id => document.getElementById(id);
const examples = [
  ["Cape Lumen", "A vintage travel poster titled 'Cape Lumen' at sunset, with a red-striped lighthouse on the right, a sailboat on the left, and three gulls."],
  ["Alpine", "A red train with three carriages on a mountain bridge by day, titled 'Alpine'."],
  ["Lagoon", "Five tropical fish on a coral reef by day, titled 'Lagoon'."],
  ["Orbit", "A red rocket on the right near a ringed planet and three moons, titled 'Orbit'."],
  ["Metropolis", "A city skyline with three towers reflected in a river at night, titled 'Metropolis'."],
  ["Sunroom", "A blue vase on the left with five white flowers, a teal mug and two red apples at dawn, titled 'Sunroom'."],
  ["Sonora", "Three hot air balloons on the right above desert mesas at sunset, titled 'Sonora'."],
  ["Starling Bay", "A moonlit travel poster titled 'Starling Bay' with a cottage on the left, two sailboats on the right and no gulls."],
];
const starters = ["A red bicycle", "Two zebras", "A sparrow", "An old clock", "A blue vase on", "Two cats and a sofa", "A bus ___ a building"];
const wait = () => new Promise(resolve=>setTimeout(resolve,0));
const buttonText = (id,text) => $(id).querySelector("span").textContent = text;
function message(id, value = "") {
  $(id).textContent = value;
  $(id).hidden = !value;
}

// Static files are relative to the Pages project. The standalone export
// provides identical bytes as data URLs, including fonts and both memories.
async function asset(path) {
  const res = await fetch(globalThis.postcardAssets?.[path] ?? "./"+path);
  if (!res.ok) throw Error("Could not load " + path);
  return res;
}
const fonts = Promise.all([400,700].map(w => document.fonts.load(w + ' 16px "Poster Sans"')));
const charset = asset("fonts/codepoints.txt").then(r=>r.text())
  .then(t=>new Set(t.trim().split(/\s+/).map(v=>parseInt(v,16))));
let patterns, memory, dictionary;
async function catalog() {
  return dictionary ??= vocabulary(await (await asset("vocabulary.json")).json());
}
async function generate(prompt,seed,style) {
  // Preserve complete poster layouts. A shared subject can also stand alone,
  // or appear alongside a noun the narrower poster planner already handles.
  if (!/^(subjects?|sketch)\b/i.test(prompt)) {
    try {
      const spec=plan(prompt,seed,style);
      if (spec.unparsed.length) await catalog();
      if (!spec.unparsed.length || !spec.unparsed.some((w,i)=>dictionary?.contains(w) ||
          dictionary?.contains(spec.unparsed.slice(i,i+2).join(" ")))) return [build(spec),spec];
    } catch(error) {
      if (!error.message.startsWith("Name a lighthouse")) throw error;
    }
  }
  const engine=await catalog(), spec=engine.plan(prompt,seed);
  return [engine.build(spec),spec];
}
async function loadBook() {
  const data = await (await asset("book.npy")).arrayBuffer();
  return new Float32Array(data, 10 + new DataView(data).getUint16(8,true), 4096);
}
function display(canvas, bytes, size) {
  canvas.width = canvas.height = size;
  canvas.getContext("2d").putImageData(new ImageData(bytes,size,size),0,0);
}
function file(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
const jsonFile = (text,name) => file(new Blob([text],{type:"application/json"}),name+".json");
// Keep vectors together so a single geometry edit fits on one line.
const pretty = obj => JSON.stringify(obj,null,2).replace(/\[\n[0-9.,eE+\-\s]+\]/g, v => v.replace(/\s+/g,"").replaceAll(",",", "));
let poster, draft, busy = false, lab, queued = false;
const mode = () => location.hash === "#prompts";
function refresh() {
  const ready = lab ? draft : poster;
  $("save").disabled = !ready || busy;
  $("trace").disabled = $("inspect").disabled = $("zoom").disabled = !poster || busy;
  $("make").disabled = busy;
  buttonText("make",lab ? "Generate prompt" : "Generate poster");
  buttonText("save",lab ? "Save plan" : "Download PNG");
  $("save").title = lab ? "Download the generated prompt and evidence as JSON" : "Download the visible poster";
  $("source").options[2].disabled = !poster?.tokens;
  $("source").options[3].disabled = !poster?.spec.latent;
  for (const [i,button] of [...$("examples").children].entries())
    button.setAttribute("aria-pressed",String($("prompt").value===examples[i][1]));
}
function choice(root,label,fn) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = label;
  b.onclick = fn;
  $(root).append(b);
  return b;
}
async function miniatures() {
  const supported = await charset;
  await fonts;
  for (const [label,prompt] of examples) {
    const thumb = document.createElement("canvas");
    thumb.setAttribute("aria-hidden","true");
    thumb.width = thumb.height = 192;
    const b = choice("examples",label,()=>{
      $("prompt").value = prompt;
      $("seed").value = "2";
      refresh();
      run(true);
    });
    b.prepend(thumb);
  }
  refresh();
  for (let i=0;i<examples.length;i++) {
    const scene = build(plan(examples[i][1],2));
    const {bytes} = await render(scene,192,{supported});
    display($("examples").children[i].firstChild,bytes,192);
    await wait();
  }
}

async function draw(scene, spec, manual) {
  const size = +$("size").value;
  const codec = $("codec").checked;
  const book = codec ? await (patterns ??= loadBook()) : null;
  await fonts;
  const progress = async fraction => {
    const label = "Rendering " + Math.round(100*fraction) + "%";
    if (manual) $("apply").textContent = label;
    else buttonText("make",label);
    await wait();
  };
  const {bytes,tokens} = await render(scene,size,{book,supported:await charset,progress});
  display($("image"),bytes,size);
  $("image").setAttribute("aria-label",spec.prompt);
  poster = {scene, spec, tokens, size};
  $("caption").textContent = [size+" × "+size, "Seed "+spec.seed, ({neon:"Neon",paper:"Cut paper",ink:"Ink",vocabulary:"Shared subjects"})[spec.resolved.style], codec && "Codec", manual && "Edited"]
    .filter(Boolean).join("  ·  ");
  message("notes",spec.unparsed.length ? "Unrecognized words — " + spec.unparsed.join(", ") : "");
}

function write(input,seed,index) {
  draft = compose(input,seed,memory,index);
  const {prompt, lookup, alternatives, inferred, relation} = draft;
  $("completion").textContent = prompt;
  buttonText("copyPrompt","Copy prompt");
  $("candidates").replaceChildren();
  $("picks").hidden = !alternatives.length;
  alternatives.forEach((r,i)=>{
    const button = choice("candidates","",()=>write(input,seed,i));
    const phrase = document.createElement("span");
    phrase.textContent = r.continuation;
    const count = document.createElement("span");
    count.textContent = r.count.toLocaleString("en-US");
    button.append(phrase,count);
    button.setAttribute("aria-pressed",String(inferred === r));
  });
  const details = [];
  if (inferred) {
    if (relation.source === "pair") {
      const {head, target, observed, direction} = inferred;
      const order = direction === "direct" ? [head,observed,target] : [target,observed,head];
      details.push("Observed “"+order.join(" ")+"”"+(direction === "reverse" ? " in reverse order." : "."));
    } else if (lookup.via) details.push("Using “"+lookup.head+"” as a broader noun for “"+lookup.via+"”.");
    details.push("Counts are images with captions linking the nouns by the observed relation.");
    if (inferred.modifier) details.push("“"+inferred.modifier.value+"” is a separate modifier seen with “"+inferred.object+"” in "+inferred.modifier.count+" images.");
  } else if (input.includes("___")) details.push("No supported relation between these subjects. The blank is unresolved.");
  else if (relation) details.push("Kept the relationship in your wording.");
  else if (!lookup.head) {
    details.push("No matching subject in memory. Kept your words and used only style defaults.");
    if (lookup.suggestions?.length) details.push("Similar spellings — " + lookup.suggestions.map(v=>v.head).join(", ")+".");
  } else details.push("No compatible addition found. Kept your wording.");
  if (Object.keys(draft.defaults).length) details.push("Framing and lighting suggestions come from preset choices.");
  $("evidence").textContent = details.join(" ");
}

async function run(scroll = false) {
  if (busy) { queued = true; return; }
  busy = true;
  refresh();
  message("error");
  message("notes");
  const isLab = lab;
  try {
    const seed = $("seed").valueAsNumber;
    if (isLab) {
      memory ??= await (await asset("prompt-memory.json")).json();
      write($("idea").value, seed);
    } else {
      const [scene,spec] = await generate($("prompt").value.trim(), seed, $("style").value);
      buttonText("make","Rendering…");
      await draw(scene,spec,false);
    }
    if (scroll && matchMedia("(max-width:820px)").matches)
      window.scrollTo({top:0,behavior:"smooth"});
  } catch (error) {
    message("error",error.message);
  } finally {
    busy = false;
    refresh();
    if (queued) { queued = false; run(scroll); }
  }
}

function switchTool() {
  lab = mode();
  for (const id of ["stage","posterInput","dimensions","styleOption","codecOption"]) $(id).hidden = lab;
  $("written").hidden = $("labInput").hidden = !lab;
  $("prompt").disabled = lab;
  $(lab ? "posters" : "prompts").removeAttribute("aria-current");
  $(lab ? "prompts" : "posters").setAttribute("aria-current","page");
  $("context").textContent = lab
    ? "Prompt lab writes text using patterns from COCO captions. It can suggest scenes beyond the subjects in Poster maker."
    : "Choose a setting above or check the prompt guide. Each scene can be edited as JSON.";
  message("error");
  message("notes");
  refresh();
  if (!(lab ? draft : poster)) run();
}
$("controls").onsubmit = e=>{e.preventDefault();run(true);};
$("controls").onkeydown = e=>{
  if ((e.metaKey || e.ctrlKey) && e.key==="Enter") $("controls").requestSubmit();
};
$("prompt").oninput = refresh;
$("style").onchange = ()=>run();
$("random").onclick = ()=>{
  $("seed").value = crypto.getRandomValues(new Uint32Array(1))[0]%1000000;
  run(true);
};
$("save").onclick = ()=>{
  if (lab) return jsonFile(pretty(draft),"prompt-plan");
  const name = (poster.spec.resolved.title || poster.spec.resolved.kind || "coast").replace(/[^a-z0-9]+/gi,"-").toLowerCase();
  const suffix = (poster.spec.resolved.style ? "-"+poster.spec.resolved.style : "") + "-" + poster.spec.seed + "-" + poster.size + ".png";
  $("image").toBlob(blob=>file(blob,name+suffix),"image/png");
};
$("guide").onclick = ()=>$("guideDialog").showModal();
$("zoom").onclick = ()=>{
  $("enlarged").querySelector("img").src = $("image").toDataURL();
  $("enlarged").showModal();
};
for (const b of document.querySelectorAll("[data-dismiss]")) b.onclick = ()=>b.closest("dialog").close();
let edits, latentEdits;
function showJson() {
  const key = $("source").value;
  $("json").value = key==="scene" ? edits : key==="latent" ? latentEdits : key==="plan" ? pretty(poster.spec) : JSON.stringify({tokens:poster.tokens});
  $("json").readOnly = $("apply").hidden = key!=="scene" && key!=="latent";
  message("editError");
}
$("inspect").onclick = ()=>{
  edits = pretty(poster.scene);
  latentEdits = poster.spec.latent && pretty(poster.spec.latent);
  $("source").value = "scene";
  showJson();
  $("editor").showModal();
};
$("json").oninput = ()=>{
  if ($("source").value==="latent") latentEdits=$("json").value;
  else edits=$("json").value;
};
$("source").onchange = showJson;
$("export").onclick = ()=>jsonFile($("json").value,$("source").value);
$("apply").onclick = async ()=>{
  busy = true;
  $("apply").disabled = $("source").disabled = true;
  refresh();
  try {
    const data=JSON.parse($("source").value==="latent"?latentEdits:edits);
    if (data.vocabulary && data.instances) {
      const engine=await catalog();
      const spec={...poster.spec,source:"vocabulary",latent:data,resolved:{kind:"subjects",style:"vocabulary"}};
      await draw(engine.expand(data),spec,true);
    } else await draw(data,poster.spec,true);
    $("editor").close();
  } catch (error) {message("editError",error.message);}
  finally {
    busy = false;
    $("apply").disabled = $("source").disabled = false;
    $("apply").textContent = "Render edits";
    refresh();
  }
};
$("copyPrompt").onclick = async ()=>{
  try {
    await navigator.clipboard.writeText(draft.prompt);
    buttonText("copyPrompt","Copied");
  } catch {
    const range = document.createRange();
    range.selectNodeContents($("completion"));
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    buttonText("copyPrompt","Text selected");
  }
};
for (const s of starters) choice("starters",s,()=>{ $("idea").value = s; run(true); });
$("prompt").value = examples[0][1];
window.addEventListener("hashchange",switchTool);
switchTool();
miniatures().catch(e=>message("error",e.message));

$("trace").onclick = ()=>{
  const {scene,spec} = poster;
  $("originalPrompt").textContent = spec.prompt;
  message("ignored",spec.unparsed.length ? "Unrecognized words — "+spec.unparsed.join(", ") : "");
  const tabs = $("subjectLinks");
  tabs.replaceChildren();
  const select = (label,fn)=>{
    const button = choice("subjectLinks",label,()=>{
      for (const b of tabs.children) b.setAttribute("aria-pressed",String(b===button));
      $("mappingJson").textContent = pretty(fn());
      $("mappingJson").scrollTop = 0;
    });
  };
  select("All fields",()=>({
    latent:spec.latent,refinement:spec.refinement,explicit:spec.explicit,controls:spec.controls,defaults:spec.defaults,seed:spec.seed,
    resolved:{style:"poster",...spec.resolved},rules:spec.rules,geometry:spec.geometry,
    groups:Object.keys(scene.groups),surface_count:Object.keys(scene.surfaces).length,
  }));
  for (const {label,roots,explicit,defaults} of subjects(spec,scene)) {
    select(label,()=>({explicit,defaults,...inspectSubject(scene,roots)}));
  }
  tabs.firstChild.click();
  $("mapping").showModal();
};
$("openScene").onclick = ()=>{ $("mapping").close(); $("inspect").click(); };
