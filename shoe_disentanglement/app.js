let exp,goal=Array(16).fill(0),current,timer;
const traits=['Horizontal position','Vertical position','Width','Height','Tilt','Profile bend','Brightness','Red vs blue','Green vs magenta','Contrast','Right-side light','Lower-side light','Area','Edge strength','Color range','Horizontal skew'];
const fmt=x=>(x>0.0049?'+':'')+(Math.abs(x)<.005?0:x).toFixed(2);
function inspect(){
 const {k,reg,t,base}=current.im.trace[point];
 const rgb=v=>Array.from(v,x=>Math.round(255*x)).join(' ');
 $('trace').textContent='('+point%64+', '+(point>>6)+') · Pattern '+(k+1)+' · Base RGB '+rgb(base)+' · Regression '+fmt(reg*255)+' · Texture '+fmt(t*255)+' · Final RGB '+rgb(current.im.out.slice(3*point,3*point+3))
}
function show(){
 clearTimeout(timer);
 current=exp.run($('methods').value,goal,+$('residual').value,+$('amount').value);
 draw($('after'),current.im.out);
 $('save').href=$('after').toDataURL();
 const n=$('methods').value==='extended'?16:12;
 for(let i=12;i<16;i++)$('extra'+i).hidden=n===12;
 $('audittext').textContent=n===12?'These four measurements stay outside the solver. Switch to All 16 to edit them or hold them steady.':'All four are now included as targets. Their sliders appear below the original twelve.';
 let worst=0,idx=0,miss=0;
 for(let i=0;i<n;i++){
  let y=current.y[i],err=Math.abs(goal[i]-y);
  $('a'+i).textContent=fmt(y);$('a'+i).className=err>.15?'warn':'value';
  if(err>worst){worst=err;idx=i}
  if(err>.15)miss++;
 }
 $('summary').textContent=(miss?miss+' of '+n+' outside tolerance. ':'All '+n+' within tolerance. ')+(worst<.005?'No measurable miss.':'Largest miss on '+traits[idx].toLowerCase()+' ('+worst.toFixed(2)+' SD).');
 $('audit').innerHTML=['Area','Edges','Color range','Skew'].map((s,j)=>'<div>'+s+'<output>'+fmt(current.y[12+j])+'</output></div>').join('');
 inspect();
}
function pending(){
 clearTimeout(timer);
 $('summary').textContent='Measuring the edit…';
 $('save').removeAttribute('href');timer=setTimeout(show,110)
}
function change(i,q){
 goal[i]=+q;
 $('g'+i).textContent=fmt(goal[i]);$('slider'+i).value=q;
 $('label'+i).classList.toggle('active',goal[i]!==0)
}
function refresh(k=-1){
 const s=+$('seed').value>>>0;$('seed').value=s;
 [style,z]=init(s,k);
 $('style').value=style;
 exp=experiment(cat,style,s,z);
 draw($('before'),exp.original.out);
 show()
}
function choose(c){
 cat=c;m=db.models[c];dim=m.mean.length/m.prob.length;rank=m.scale.length/m.prob.length;
 [...$('cats').children].forEach((b,i)=>b.classList.toggle('on',i===c));
 $('style').innerHTML=Array.from(m.prob,(p,k)=>'<option value="'+k+'">Style '+(k+1)+' · '+(p*100).toFixed(1)+'%</option>').join('');
 $('residual').innerHTML=Array.from({length:rank-12},(_,i)=>'<option value="'+i+'">Residual '+(i+1)+' of '+(rank-12)+'</option>').join('');
 $('residual').value=0;refresh()
}
names.forEach((v,c)=>{const b=document.createElement('button');b.textContent=v;b.onclick=()=>choose(c);$('cats').append(b)});
traits.forEach((label,i)=>{
 let el=document.createElement('div');el.className='metric';el.id='extra'+i;
 el.innerHTML='<label for="slider'+i+'" id="label'+i+'">'+label+'</label><input id="slider'+i+'" type="range" min="-1.5" max="1.5" step=".05" value="0"><output id="g'+i+'">0.00</output><output id="a'+i+'"></output>';
 $('traits').append(el);$('slider'+i).oninput=ev=>{change(i,ev.target.value);pending()};
 $('label'+i).onclick=ev=>{ev.preventDefault();change(i,0);pending()}
});
$('seed').onchange=()=>refresh();$('style').onchange=()=>refresh(+$('style').value);
$('next').onclick=()=>{$('seed').value=(+$('seed').value+1)>>>0;refresh()};
$('methods').onchange=pending;$('residual').onchange=pending;
$('amount').oninput=()=>{$('resval').textContent=fmt(+$('amount').value);pending()};
$('reset').onclick=()=>{for(let i=0;i<16;i++)change(i,0);$('amount').value=0;$('amount').oninput()};
$('after').onclick=ev=>{let r=$('after').getBoundingClientRect();point=idx(Math.floor((ev.clientX-r.left)/r.width*64),Math.floor((ev.clientY-r.top)/r.height*64),64);inspect()};
$('resval').textContent='0.00';change(7,-.6);choose(1);
