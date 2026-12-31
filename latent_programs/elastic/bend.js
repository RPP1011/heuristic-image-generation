// Offsets are in 1/64 pixel units. Compute each rounded vertex once.
function deform(g, data, mix) {
  const [cx,cy,nodes]=data, memo=new Map();
  function delta(x,y) {
    const id=49*y+x;
    if(memo.has(id)) return memo.get(id);
    const i=Math.min(15,Math.floor(x/3)), j=Math.min(15,Math.floor(y/3));
    const u=x-3*i,v=y-3*j;
    const value=[0,1].map(axis=>{
      let d=0;
      for(let k=0;k<3;k++) {
        const a=nodes[k][j], b=nodes[k][j+1];
        d+=mix[k]*((3-v)*((3-u)*a[i][axis]+u*a[i+1][axis])
                        +v*((3-u)*b[i][axis]+u*b[i+1][axis]));
      }
      return round(Math.round(d*25/(64*9)*1e9)/1e9);
    });
    memo.set(id,value);
    return value;
  }
  for(const p of g.parts) {
    const i=(p.x+cx-2)/4,j=(p.y+cy-2)/4;
    const offsets=[delta(i,j),delta(i+1,j),delta(i+1,j+1),delta(i,j+1)];
    const shift=[0,1].map(k=>round(offsets.reduce((s,d)=>s+d[k],0)/100));
    p.x+=shift[0];p.y+=shift[1];
    p.warp=offsets.map(pair=>pair.map((x,k)=>x-25*shift[k]));
  }
}
let bendSources=[],panelSource;
function expandBends(scene, manual=null) {
  bendSources=[];
  for(const [i,g] of scene.groups.entries()) {
    const m=manual ? manual[i-1] : g.motion;
    delete g.motion;
    if(m && (manual || $('fit').value==='2')) {
      bendSources[i]={m,fixed:structuredClone(g),manual:!!manual};
      if(!manual) deform(g,m,m[3]);
    }
  }
}
const coeffs=['A','B','C'].map(name=>{
  const lab=document.createElement('label'),field=document.createElement('input');
  field.type='number';field.min=0;field.step=1;field.value=1;
  field.id='weight'+name;field.style.width='68px';
  field.oninput=showPoint;
  lab.append(name,document.createElement('br'),field);
  $('coeffs').append(lab);
  return field;
});
function weights(){
  const a=coeffs.map(f=>Number(f.value)),s=a.reduce((x,y)=>x+y,0);
  return a.every(v=>v>=0)&&s>0&&Number.isFinite(s) ? a.map(v=>v/s) : null;
}
function showPoint() {
  const p=weights();
  $('applyBend').disabled=!p;
  if(!p)return;
  $('point').setAttribute('cx',80*p[1]+160*p[2]);
  $('point').setAttribute('cy',134*(1-p[1]));
}
function propose(mix){
  coeffs.forEach((v,i)=>v.value=Math.round(100*mix[i]));
  showPoint();
}
function refreshBend(){
  const source=$('case').value==='current' && bendSources[+$('gi').value];
  $('bend').hidden=!source;
  if(source && source!==panelSource) {
    const s=source.m[3];
    $('sourceMix').textContent=source.manual?'Starts unbent. A, B and C follow the three observation fields.':'Seeded weights   '+s.map((x,i)=>'ABC'[i]+' '+Math.round(100*x)+'%').join('   ·   ');
    propose(s);
  }
  panelSource=source;
}
function locate(e){
  const svg=$('triangle'),pt=svg.createSVGPoint();
  pt.x=e.clientX;pt.y=e.clientY;
  const {x,y}=pt.matrixTransform(svg.getScreenCTM().inverse());
  const b=clamp(1-y/134,0,1),c=clamp((x-80*b)/160,0,1-b);
  propose([1-b-c,b,c]);
}
$('triangle').onpointerdown=e=>{$('triangle').setPointerCapture(e.pointerId);locate(e)};
$('triangle').onpointermove=e=>{if($('triangle').hasPointerCapture(e.pointerId))locate(e)};
$('applyBend').onclick=()=>{
  if(!panelSource||!weights()) return;
  const g=structuredClone(panelSource.fixed);
  deform(g,panelSource.m,weights());
  historyStep();
  group().parts.forEach((p,i)=>{
    const {x,y,warp}=g.parts[i];
    Object.assign(p,{x,y,warp});
  });
  ui();
};
