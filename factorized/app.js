const $=id=>document.getElementById(id);
let A,B,c=1,mode='swap',choice=[false,true,false,false,false],timer,reference;
function paint(name,obj){
 const canvas=$(name);canvas.width=canvas.height=64;
 const ctx=canvas.getContext('2d'),im=ctx.createImageData(64,64);
 for(let i=0;i<4096;i++){
  for(let j=0;j<3;j++)im.data[4*i+j]=255*obj.out[3*i+j];
  im.data[4*i+3]=255
 }
 ctx.putImageData(im,0,0)
}
const signed=x=>(x>=.005?'+':'')+(Math.abs(x)<.005?0:x).toFixed(2);
function state(){
 const target=+$('trait').value,amount=+$('amount').value,n=parseInt($('scope').value),lock=$('scope').value.endsWith('b');
 return {target,amount,n,lock}
}
function renderPage(){
 clearTimeout(timer);
 const {target,amount,n,lock}=state(),editing=mode==='edit';
 const r=editing?solve(A,target,amount,lock,n):swap(A,B,choice,+$('material').value);
 paint('out',r);$('save').href=$('out').toDataURL();
 const ref=measure(reference.out),delta=measure(r.out).map((v,i)=>(v-ref[i])/scales[c][A.k][i]);
 let err=delta.map((v,i)=>Math.abs(v-(i===target?amount:0)));
 const bad=err.slice(0,n).filter(x=>x>.15).length;
 const diff=Math.max(...r.mask.map((x,i)=>Math.abs(x-reference.mask[i])));
 $('status').textContent=editing?measures[target]+' changed by '+signed(delta[target])+' SD. '+(bad?bad+' of '+n+' checks missed.':'All '+n+' checks passed.'):(diff===0?'The internal silhouette is identical to A.':'The silhouette comes from B.')+' '+(choice.filter(Boolean).length)+' of 5 components from B.';
 $('context').textContent='A uses style '+(A.k+1)+' and '+materialNames[A.tag].toLowerCase()+'. B uses style '+(B.k+1)+' and '+materialNames[B.tag].toLowerCase()+'.';
 $('stats').innerHTML=delta.map((q,i)=>{
    const fail=editing&&i<n&&err[i]>.15;
    const width=Math.min(50,Math.abs(q)*50);
    return '<div class="reading '+(fail?'warn':'')+'"><div class="line"><span>'+(editing&&i===target?'● ':'')+measures[i]+'</span><span class="num">'+signed(q)+'</span></div><div class="track"><div class="bar" style="left:'+(q<0?50-width:50)+'%;width:'+width+'%"></div></div></div>'
 }).join('');
 $('explain').textContent=editing?'The dot marks the target. Orange marks errors over 0.15 SD. '+(n===12?'The last four measurements are unrestrained.':'All 16 measurements are checked.'):'Swaps can change several visible traits at once. Switch to Target a trait to limit changes to the other readings.'
}
function update(){
 const {target,amount,lock}=state();
 $('value').textContent=signed(amount)+' SD';
 $('help').textContent=lock?'Only '+types[groups[target]].toLowerCase()+' coordinates can move.':'The solver can use all 72 coordinates to compensate for unwanted changes.';
 types.forEach((v,i)=>{let b=$('toggle'+i);b.textContent=choice[i]?'From B':'From A';b.className=choice[i]?'on':'';b.setAttribute('aria-pressed',String(choice[i]))});
 let tag=+$('material').value;
 $('materialHelp').textContent=tag===-1?'Use the sampled material response or change its tag while retaining individual variation.':weights(c).tag_counts[tag]+' fitting examples in this category. Small groups give uncertain effects.';
 clearTimeout(timer);
 if(mode==='edit'){$('status').textContent='Solving the edit…';$('save').removeAttribute('href');timer=setTimeout(renderPage,100)}
 else renderPage()
}
function pair(){
 A=drawShoe(c,+$('seedA').value);B=drawShoe(c,+$('seedB').value);
 reference=render(c,A.z,noiseBands(A.noise));paint('base',reference);paint('donor',render(c,B.z,noiseBands(B.noise)));
 [...$('cats').children].forEach((e,i)=>e.className=i===c?'on':'');
 update()
}
function tab(editing){
 mode=editing?'edit':'swap';$('swaps').hidden=editing;$('all').hidden=editing;$('edits').hidden=!editing;
 $('swapTab').className=editing?'':'on';$('editTab').className=editing?'on':'';update()
}
types.forEach((name,i)=>{
 let row=document.createElement('div');row.className='row';row.innerHTML='<span>'+name+'</span><button id="toggle'+i+'" aria-label="Take '+name+' from B"></button>';
 $('choices').append(row);$('toggle'+i).onclick=()=>{choice[i]=!choice[i];update()}
});
classNames.forEach((name,i)=>{let b=document.createElement('button');b.textContent=name;b.onclick=()=>{c=i;pair()};$('cats').append(b)});
$('material').innerHTML='<option value="-1">As sampled</option>'+materialNames.map((v,i)=>'<option value="'+i+'">'+v+'</option>').join('');
function populate(){
 let n=parseInt($('scope').value),prior=+$('trait').value;
 $('trait').innerHTML=measures.slice(0,n).map((v,i)=>'<option value="'+i+'">'+v+'</option>').join('');
 $('trait').value=prior<n?prior:0
}
populate();$('trait').value=2;
$('seedA').onchange=$('seedB').onchange=pair;
$('next').onclick=()=>{for(let k of ['seedA','seedB'])$(k).value=(+$(k).value+1)>>>0;pair()};
$('all').onclick=()=>{choice.fill(true);$('material').value=-1;update()};
$('reset').onclick=()=>{choice.fill(false);$('material').value=-1;$('amount').value=0;update()};
$('scope').onchange=()=>{populate();update()};$('trait').onchange=$('material').onchange=$('amount').oninput=update;
$('editTab').onclick=()=>tab(true);$('swapTab').onclick=()=>tab(false);pair()
