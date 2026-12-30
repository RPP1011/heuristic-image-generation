const $=id=>document.getElementById(id);
const palette=['#25323c','#c95945','#a97040','#dfba7f','#278072','#547bba','#91587c','#c6c6c4'];
let current={i:7,k:0,a:0,b:0,color:palette[1],strength:0,weight:.5,mode:'photo'};
function paint(canvas,values){
 const ctx=canvas.getContext('2d'),img=ctx.createImageData(64,64);
 for(let i=0;i<4096;i++){
    for(let c=0;c<3;c++)img.data[i*4+c]=values[3*i+c];
    img.data[i*4+3]=255
 }
 ctx.putImageData(img,0,0)
}
function button(box,label,handler){
 const b=document.createElement('button');b.setAttribute('aria-label',label);b.title=label;b.onclick=handler;
 $(box).append(b);return b
}
const pressed=(b,yes)=>b.setAttribute('aria-pressed',String(yes));
function tile(box,label,handler){
 let b=button(box,label,handler),c=document.createElement('canvas');c.width=c.height=64;b.append(c);
 return c
}
function refresh(previews=false){
 const s=current;
 $('title').textContent='Shoe '+String(s.i+1).padStart(2,'0')+' / 48';
 $('variant').textContent='Surface '+(s.k+1)+' of 3';
 $('strength').value=Math.round(s.strength*100);$('amount').textContent=$('strength').value+'%';
 $('method').value=s.weight===.5?'.5':String(s.weight);
 for(let k of ['a','b']){
   $('axis'+k.toUpperCase()).value=s[k];$(k).textContent=s[k].toFixed(2)+' SD'
 }
 pressed($('photo'),s.mode==='photo');pressed($('mask'),s.mode==='mask');
 Array.from($('tiles').children).forEach((b,j)=>pressed(b,j===s.i));
 Array.from($('swatches').children).slice(0,8).forEach((b,j)=>pressed(b,s.strength>0&&palette[j]===s.color));
 picker.value=s.color;
 Array.from($('variants').children).forEach((b,k)=>{
   if(previews)paint(b.children[0],render({...s,k,strength:0,mode:'photo',a:0,b:0}));
   pressed(b,k===s.k)
 });
 paint($('output'),render(s));
 $('save').href=$('output').toDataURL();
 $('save').download='shoe-'+(s.i+1)+'-'+(s.k+1)+'-'+s.mode+'.png'
}
function change(i){
 current={...current,i:(i+48)%48,k:0,a:0,b:0,strength:0,weight:.5,mode:'photo'};
 refresh(true)
}
function tint(value){
 current.color=value;current.mode='photo';if(!current.strength)current.strength=.7;refresh()
}
palette.forEach(color=>button('swatches',color,()=>tint(color)).style.background=color);
const picker=document.createElement('input');picker.type='color';picker.setAttribute('aria-label','Custom target color');picker.oninput=()=>tint(picker.value);$('swatches').append(picker);
for(let k=0;k<3;k++)tile('variants','Surface '+(k+1),()=>{current.k=k;current.mode='photo';refresh()});
for(let i=0;i<48;i++)paint(tile('tiles','Shoe '+(i+1),()=>change(i)),render({...current,i}));
$('prev').onclick=()=>change(current.i-1);$('next').onclick=()=>change(current.i+1);
$('reset').onclick=()=>change(current.i);
$('shuffle').onclick=()=>{
 const pick=n=>Math.floor(Math.random()*n);
 current={i:pick(48),k:pick(3),a:(pick(201)-100)/100,b:(pick(201)-100)/100,color:palette[pick(8)],strength:(20+pick(55))/100,weight:.5,mode:'photo'};
 refresh(true)
};
for(let mode of ['photo','mask'])$(mode).onclick=()=>{current.mode=mode;refresh()};
$('axisA').oninput=()=>{current.a=+$('axisA').value;refresh()};
$('axisB').oninput=()=>{current.b=+$('axisB').value;refresh()};
$('strength').oninput=()=>{current.mode='photo';current.strength=+$('strength').value/100;refresh()};
$('method').onchange=()=>{current.weight=+$('method').value;current.mode='photo';if(!current.strength)current.strength=.7;refresh()};
refresh(true)
