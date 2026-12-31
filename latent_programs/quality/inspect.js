const list=$('trial');
list.replaceChildren(...language.map(([key,kind,prompt,seed],i)=>new Option(prompt+'  /  '+seed,i)));
let token=0;
async function selectTrial(i){
  const index=(i+language.length)%language.length;
  const generation=++token;
  list.value=index;
  const [key,kind,prompt,seed,packed]=language[index];
  try{
    const data=Uint8Array.from(atob(packed),c=>c.charCodeAt(0));
    const stream=new Blob([data]).stream().pipeThrough(new DecompressionStream('gzip'));
    const scene=JSON.parse(await new Response(stream).text());
    if(token!==generation)return;
    for(const group of scene.groups){
      group.parts=group.parts.map(p=>({type:p[0],x:p[1],y:p[2],width:p[3],height:p[4],angle:p[5],rgb:p.slice(6,9),gain:p.slice(9,12),opacity:p[12]}));
    }
    cases.current=scene;
    if(!$('case').querySelector('[value="current"]'))$('case').append(new Option('Selected scene','current'));
    $('case').value='current';
    mode='parent';
    start();
    $('gi').value=1;
    parts();
    $('number').textContent=(index+1)+' of '+language.length+'   ·   '+({base:'Original vocabulary',novel:'New vocabulary',pair:'Pair reversal'})[kind]+'   ·   '+key;
  }catch(error){$('err').textContent=error.message}
}
list.onchange=()=>selectTrial(Number(list.value));
$('prev').onclick=()=>selectTrial(Number(list.value)-1);
$('next').onclick=()=>selectTrial(Number(list.value)+1);
selectTrial(0);
