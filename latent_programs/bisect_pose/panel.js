const switchesPose=['Outline & links','Material grid'];
const switchesBands=['Outline','Broad color','Mid detail','Fine detail','Links & variation'];
const routes={
 zebra:[switchesPose,'“A red zebra above a blue zebra” · Seed 1049. Check either field to take it from the first learned pose of the same word. The background and parent transforms stay fixed. This recovery was chosen after viewing the full panel.'],
 bird:[switchesPose,'“A red bird above a blue bird” · Seed 1049. The same exchange makes this example worse. Pose zero is not a general solution.'],
 zebraBands:[switchesBands,'Only the lower zebra changes. Three registered observations stay fixed. Each switch gives the third observation priority over the first for that field. The supplied source order is a diagnostic choice.'],
 birdBands:[switchesBands,'Repeat the weighting experiment on the lower bird. The reported error is distance from the alternative blend. It is not a quality measure.'],
 forward:[['Setting','Placement','Pose & cells','Color'],'“A red airplane above a blue airplane” · Seed 1049. Checked levels come from the written reference. Unchecked levels come from the prompt. Placement fits the chosen pose. The prompt leaves the exact sky and pose open.'],
 inverse:[['RGB levels','Pattern IDs','Pattern gains','Region links'],'Start from the written planes. Check a field to use its estimate from rendered RGB. The encoder receives the true pose and opacity and sees one image three times. Move the selected region 12 units right and 8 up.'],
 twins:[['Split the region'],'Both programs give exactly the same initial pixels. Switch the split on and off with the move enabled. The selected cell stays fixed across the two tests.'],
 laptop:[['Stronger palette','Paint every cell'],'“A red laptop above a blue laptop” · Only the RGB fields can change. The upper laptop misses the red threshold. Compare changing the palette with changing the material mask.'],
 frisbee:[['Stronger palette','Paint every cell'],'“A red frisbee above a blue frisbee” · The lower object retains yellow. Both comparisons keep geometry fixed. A stronger color does not establish that the object is recognizable.']
};
function switches(){
 const key=$('route').value,[names,description]=routes[key];
 $('desc').textContent=description;
 $('toggles').replaceChildren();
 for(const name of names){
   const label=document.createElement('label'),box=document.createElement('input');
   box.type='checkbox';box.onchange=prepare;
   label.append(box,name);$('toggles').append(label);
 }
 $('move').checked=false;
 $('moveBox').hidden=!['inverse','twins'].includes(key);
 prepare();
}
function prepare(){
 const key=$('route').value,code=[...$('toggles').querySelectorAll('input')].map(b=>+b.checked).join('');
 let newScene,report;
 const probe=key==='twins'||key==='inverse';
 if(key.endsWith('Bands')){
   const word=key.slice(0,-5),v=bands[word].rows[code];
   newScene=cases[word+'-band-'+code];
   report='Lower outline overlap '+(v.overlap*100).toFixed(1)+'% · Error to all switches on '+v.mae.toFixed(2)+' / 255';
 }else if(['zebra','bird'].includes(key)){
   newScene=cases[key+'-'+code];
   const [top,bottom]=newScene.groups.slice(1);
   report='Upper '+top.parts.length+' cells · Lower '+bottom.parts.length+' cells · Placement and scene fixed';
 }else if(!probe){
   const v=key==='forward'?forward[code]:color[key].results['paint-'+code];
   newScene=cases[key==='forward'?code:key+'-paint-'+code];
   report='Upper red margin '+v.margin[0].toFixed(1)+' · Lower blue margin '+v.margin[1].toFixed(1)+' · '+(v.passes?'Pass':'Miss')+' at 32';
   if(key==='forward')report+=' · Subject error '+v.subject.toFixed(1)+' / 255';
 }else{
   newScene=structuredClone(cases['1111']);
   if(key==='twins'&&code==='1')newScene=structuredClone(cases.twin);
   if(key==='inverse'){
     for(let i=1;i<=2;i++){
       const g=newScene.groups[i],e=cases.recovered.groups[i];
       if(code[3]==='1')g.regions=e.regions.slice();
       inverse.switches.slice(0,3).forEach((field,j)=>{
         if(code[j]==='1')g.parts.forEach((p,n)=>p[field]=structuredClone(e.parts[n][field]));
       });
     }
   }
   const v=key==='twins'?(code==='1'?inverse.twin:inverse.reference):inverse.decoded.scores[code];
   const g=newScene.groups[1],t=g.regions[inverse.anchor];
   if($('move').checked)g.parts.forEach((p,i)=>{
     if(g.regions[i]===t){p.x+=inverse.step[0];p.y+=inverse.step[1]}
   });
   report='Selected '+v.moves+' of '+g.parts.length+' cells · Initial error '+v.mae.toFixed(2)+' · After move '+v.edited_mae.toFixed(2)+' / 255';
 }
 $('report').textContent=report;
 cases.current=newScene;
 if(!$('case').querySelector('[value="current"]'))$('case').append(new Option('Current','current'));
 $('case').value='current';start();
 $('gi').value=key.endsWith('Bands')||key==='zebra'?'2':'1';parts();$('ni').value=probe?String(inverse.anchor):'0';
 mode=probe?'region':'parent';ui();
}
for(const [id,on] of [['all',true],['off',false]])$(id).onclick=()=>{
 for(const box of $('toggles').querySelectorAll('input'))box.checked=on;
 prepare();
};
$('route').onchange=switches;$('restart').onclick=prepare;$('move').onchange=prepare;
$('upload').addEventListener('change',()=>{$('report').textContent='Import requested. Reset geometry to return to the preset.'});
switches();
