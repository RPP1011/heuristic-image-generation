let materials=[],paintSource=null;
function loadPalette(scene){
  materials=scene.groups.map(g=>g.material);
  for(const g of scene.groups) delete g.material;
  $('allCells').checked=false;
  paintSource=null;
}
function refreshPalette(){
  const selected=$('case').value==='current' && materials[+$('gi').value];
  $('paintLab').hidden=!selected;
  if(!selected)return;
  const [term,pose,requested,tones]=selected;
  if(selected!==paintSource){
    paintSource=selected;
    $('palette').replaceChildren();
    $('pigmentTitle').textContent=term+'   ·   Pose '+(pose+1);
    for(const [key,[rgb,count,local]] of Object.entries(tones)){
      const button=document.createElement('button'),sample=document.createElement('i');
      sample.style.background=rgb?'rgb('+rgb.join(',')+')':'linear-gradient(135deg,#e9dfcf 50%,#8d9389 50%)';
      button.id='dye-'+key;
      button.append(sample,document.createTextNode(key));
      button.disabled=!local;
      button.title=count===null?'Remove the color modifier':count+' independent photographs';
      button.onclick=()=>{
        const encoded=tones[key][key!=='original' && $('allCells').checked?3:2];
        if(!encoded)return;
        const bytes=atob(encoded);
        historyStep();
        group().parts.forEach((p,j)=>p.rgb=[0,1,2].map(c=>bytes.charCodeAt(3*j+c)));
        $('compare').value='edited';
        ui();
      };
      $('palette').append(button);
    }
  }
  const current=group().parts.map(p=>String.fromCharCode(...p.rgb)).join('');
  const encoded=btoa(current);
  let result='Custom colors in this group.';
  for(const [key,[rgb,count,local,all]] of Object.entries(tones)){
    const match=(encoded===local || encoded===all);
    $('dye-'+key).setAttribute('aria-pressed',String(match));
    if(match){
      result=key==='original'?'Original surface. Select a color to change its main material.':
        key+'   ·   '+count+' reference photos whose narration omits “'+term+'”. '+(encoded===all?'All cells.':'Main material.');
    }
  }
  if(requested&&!tones[requested][2])result+=' No independent evidence for “'+requested+'” with this subject.';
  $('sourceCount').textContent=result;
}
