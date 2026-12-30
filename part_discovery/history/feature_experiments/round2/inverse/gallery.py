"""Build an offline side-by-side image comparison after report.py."""
from pathlib import Path
root=Path(__file__).parent
page="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Feature reconstruction · Heuristic Learning</title>
<style>
*{box-sizing:border-box}body{font:16px/1.45 system-ui;max-width:1120px;margin:0 auto;padding:3.6vw;background:#f6f7f2;color:#18313c}
header{color:#126859;letter-spacing:.1em;font-size:.79rem;font-weight:750}h1{font-size:clamp(1.8rem,4.5vw,3.1rem);line-height:1.1;letter-spacing:-.04em;margin:.4em 0}p{max-width:75ch}nav{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:22px 0}button,select{font:inherit;color:inherit;background:white;padding:.48rem;border:1px solid #bccbc7;border-radius:5px;cursor:pointer}
button{background:#116557;color:white;padding:.5rem .95rem}main{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1.2vw}img{width:100%;display:block;margin-top:10px}section select{width:100%;font-weight:600}section:first-child div{padding:.48rem;border:1px solid transparent;font-weight:600}small{display:block;color:#13695d;padding:.5em 0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:.42rem .6rem;border-bottom:1px solid #d2dcd8}td:first-child,th:first-child{text-align:left}tr.on{background:#ddede5}h2{margin:1.4em 0 .3em}footer{margin-top:1.6rem;color:#3f565d;font-size:.9rem}
@media(max-width:710px){main{grid-template-columns:repeat(2,minmax(0,1fr))}section:first-child{grid-column:1/-1;width:50%;margin:auto}select,table,small{font-size:.83rem}td,th{padding:.38rem .26rem}nav{gap:4px}button{padding:.5rem}}
</style>
<header>HEURISTIC LEARNING &nbsp; / &nbsp; VISION EXPERIMENTS</header>
<h1>What can the features reconstruct?</h1>
<p>Compare two decoders against the same 168 × 168 reference. Use the menus to change the feature records. The 12 examples follow the original validation order.</p>
<nav><button id="prev" aria-label="Previous photo">←</button><select id="case" aria-label="Photo"></select><button id="next" aria-label="Next photo">→</button></nav>
<main><section><div>Reference</div><img alt="Reference" id="source"><small>Full frame, resized to a square</small></section>
<section><select id="a" aria-label="First representation"></select><img id="imga" alt="First reconstruction"><small id="ma"></small></section>
<section><select id="b" aria-label="Second representation"></select><img id="imgb" alt="Second reconstruction"><small id="mb"></small></section></main>
<h2>Averages across 80 held-out images</h2>
<p>Higher PSNR means less RGB error. SSIM measures structural similarity in brightness. MAE is the average absolute brightness error on a 0–255 scale.</p>
<table><thead><tr><th>Features</th><th>PSNR ↑</th><th>SSIM ↑</th><th>MAE ↓</th></tr></thead><tbody id="rows"></tbody></table>
<footer>Linear decoders trained on 320 separate photos. Each predicts 3 × 3 RGB blocks from local features. The 71 measurements include 62 gradient coordinates and nine color statistics. The 10-bit version stores quantized brightness and two color differences per site. L0, L1 and L2 use successively smaller grids of discrete IDs. Edge repetition affects image borders. All bit counts exclude decoder storage. Source photos from COCO via PACO-LVIS. The selector shows the COCO image ID.</footer>
<script>
const {ids,metrics,images}=DATA_HERE;
const $=id=>document.getElementById(id);
const labels={full:'All 71 measurements',edges:'62 gradient coordinates',color:'9 color statistics',mean10:'10-bit mean color',mean24:'24-bit mean color',color36:'36-bit color statistics',color54:'54-bit color statistics',L0:'L0 · Patch IDs',L1:'L1 · Pattern IDs',L2:'L2 · Group IDs','L0+L1':'L0 + L1 IDs',shuffled:'Shuffled L0 IDs',constant:'Constant mean color'};
ids.forEach((id,i)=>$('case').add(new Option((i+1)+' / '+ids.length+' · COCO '+id,i)));
for(const k of ['a','b'])for(const [key,label] of Object.entries(labels))$(k).add(new Option(label,key));
$('a').value='full';$('b').value='L0';
function render(){
 const n=Number($('case').value),prefix='data:image/png;base64,';
 $('source').src=prefix+images.source[n];
 for(const k of ['a','b']){
  const key=$(k).value;
  $('img'+k).src=prefix+images[key][n];$('img'+k).alt=labels[key];
  $('m'+k).textContent=metrics[key][0].toFixed(2)+' dB · 80-image average';
 }
 $('rows').innerHTML=Object.keys(labels).sort((a,b)=>metrics[b][0]-metrics[a][0]).map(key=>{
 const [p,s,m]=metrics[key],on=[$('a').value,$('b').value].includes(key);
 return '<tr class="'+(on?'on':'')+'"><td>'+labels[key]+'</td><td>'+p.toFixed(2)+' dB</td><td>'+s.toFixed(3)+'</td><td>'+m.toFixed(2)+'</td></tr>';
 }).join('');
}
for(const k of ['a','b','case'])$(k).onchange=render;
for(const [k,d] of [['prev',-1],['next',1]])$(k).onclick=()=>{$('case').value=(+$('case').value+d+ids.length)%ids.length;render()};
render();
</script></html>"""
(root/'feature_reconstruction.html').write_text(page.replace('DATA_HERE',(root/'gallery_data.json').read_text()))
