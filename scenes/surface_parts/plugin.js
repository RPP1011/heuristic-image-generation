const painter=surfaceRenderer(engine,bank,/*TEXTURES*/);
const explanations={
  predict:'Edge filters learned on separate photos sharpen a 32 × 32 color sketch of each fragment.',
  coarse:'Each fragment carries only a 32 × 32 sketch, enlarged with bilinear interpolation.',
  coded:'Three levels of local pattern codes retain the source fragment’s fine structure.',
  scramble:'Each detail patch is rotated 180° in place. Its position and strength stay fixed.',
  vector:'The initial polygon-based illustration uses up to nine colors for each fragment.'
};
let revision=0;
const explanation=document.createElement('p');
explanation.className='small';
el('note').after(explanation);
el('mode').onchange=()=>{el('trace').checked=false;paint()};
async function surfaceView(){
  const current=++revision;
  const mode=el('mode').value, trace=el('trace').checked;
  const buttons=['svg','png','program'].map(el);
  buttons.forEach(b=>b.disabled=true);
  el('canvas').style.opacity='.75';
  explanation.textContent=trace?'The two source regions are shown in teal and orange.':explanations[mode];
  try{
    let next;
    if(trace||mode==='vector')next=URL.createObjectURL(new Blob([result.svg],{type:'image/svg+xml'}));
    else{
      const {canvas}=await painter.render(promptText,seed,mode,structuredClone(changes));
      if(current!==revision)return;
      next=canvas.toDataURL();
      result.svg='<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024"><image width="1024" height="1024" href="'+next+'"/></svg>';
    }
    if(uri&&uri.startsWith('blob:'))URL.revokeObjectURL(uri);
    uri=next;
    el('canvas').src=uri;
    await el('canvas').decode();
    if(current===revision){
      buttons.forEach(b=>b.disabled=false);
      el('canvas').style.opacity='1';
      el('svg').textContent=trace||mode==='vector'?'SVG':'Raster SVG';
    }
  }catch(e){if(current===revision)el('error').textContent='Render error · '+e.message}
}
