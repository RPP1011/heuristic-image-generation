// Browser compiler for the same geometric coordinates as generate.plan.
// Embed the quantized vocabulary and random choices, never rendered pictures.
const params=new Int8Array(Uint8Array.from(atob(language.params), c=>c.charCodeAt(0)).buffer);
delete language.params;
function median(v){
 if(!v.length)return 22;
 v.sort((a,b)=>a-b);let i=Math.floor(v.length/2);
 return .5*(v[i]+v[v.length-1-i]);
}
function fromWords(text,seed){
 let tokens=text.toLowerCase().match(/[a-z]+/g)||[];
 if(tokens.length>1)tokens=tokens.filter(w=>!['an','a','the','of','to'].includes(w));
 if(![1,3].includes(tokens.length))throw Error('Use one term or two terms with a spatial phrase.');
 const pair=tokens.length===3, index=pair?[tokens[0],tokens[2]]:[tokens[0]];
 const [choices,middle,jitter,draw]=language.seeds[seed][+pair];
 let ext=[],colors=[];
 const groups=index.map((w,slot)=>{
  let id=language.names.indexOf(w);
  if(id<0)throw Error('Unknown word “'+w+'”. Check the vocabulary.');
  const [mode,strength,color,angle,wide,tall]=choices[slot],start=(id*2+mode)*576*8;
  let a=24,b=24,c=-1,d=-1,count=0,fringe=[[],[],[]],parts=[];
  for(let i=0;i<576;i++){
   let x=i%24,y=i/24|0,k=start+i*8;
   if(params[k+7]>=14){a=Math.min(x,a);b=Math.min(y,b);c=Math.max(x,c);d=Math.max(y,d);count++}
  }
  if(count<8){a=0;b=0;c=23;d=23}
  let cx=(a+c+1)*2,cy=(b+d+1)*2,w0=(c-a+1)*4,h0=(d-b+1)*4;
  const scale=(pair?113:202)/Math.max(61,w0,h0),width=round(100*scale*wide),height=round(100*scale*tall);
  for(let i=0;i<576;i++){
   const k=start+i*8,raw=params[k+7],opacity=round(clamp((raw-4)*1.28,0,31));
   let rgb=[0,1,2].map(j=>clamp(round(params[k+j+1]*strength+color[j]),0,31));
   if(raw<10)rgb.forEach((v,j)=>fringe[j].push(v));
   if(!opacity)continue;
   parts.push({type:params[k],x:4*(i%24)+2-cx,y:4*(i/24|0)+2-cy,width:4,height:4,angle:0,rgb,
    gain:[0,1,2].map(j=>clamp(round(params[k+4+j]*strength),-31,31)),opacity});
  }
  if(!parts.length)throw Error('Insufficient evidence for this mode.');
  colors.push(fringe.map(median));ext.push([w0*width/100,h0*height/100]);
  return {x:middle[0],y:middle[1],angle,width,height,parts,join:true};
 });
 if(pair){
  let law=language.angles[tokens[1]];
  if(!Array.isArray(law))throw Error('Try “above”, “below”, “left of” or “right of”.');
  let rad=(law[0]+jitter*8*(1-law[1]/1000))*Math.PI/180,
   dir=[Math.cos(rad),Math.sin(rad)],sz=ext.map(([w,h])=>w*Math.abs(dir[0])+h*Math.abs(dir[1])),
   gap=Math.max(5,law[2]*draw/16),dist=(sz[0]+sz[1])/2+gap;
  groups.forEach((g,i)=>{
   let k=(i?-1:1)*dist/2+(sz[1]-sz[0])/4;
   g.x=round(middle[0]+dir[0]*k);g.y=round(middle[1]+dir[1]*k);
  });
 }
 let background=[0,1,2].map(c=>round(17+.32*colors.reduce((s,v)=>s+v[c],0)/colors.length));
 return {side:256,background,shared:{},groups};
}
$('textform').onsubmit=e=>{
 e.preventDefault();
 try{
  const name=$('prompt').value;
  cases.generated=fromWords(name,Number($('seed').value));
  if(!$('case').querySelector('[value="generated"]'))$('case').append(new Option('From words','generated'));
  $('case').value='generated';mode='parent';start();
 }catch(error){$('err').textContent=error.message}
};
$('vocab').textContent=language.names.join('  ');
