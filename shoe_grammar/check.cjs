// Smoke test all event handlers and expansions with a small in-memory canvas.
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const elements={};
function element(){
 const image=new Uint8Array(64*64),ctx={
     fillRect(x,y,w,h){
         const color=['white','#99acb8','#e65b19','#e1e8e9','#592712'].indexOf(this.fillStyle);
         for(let i=Math.max(0,y/8|0);i<Math.min(64,(y+h)/8|0);i++)
             image.fill(color,i*64+Math.max(0,x/8|0),i*64+Math.min(64,(x+w)/8|0))
     },
     beginPath(){},arc(){},stroke(){}
 };
 return {children:[],width:512,height:512,image,getContext(){return ctx},
         append(x){this.children.push(x)},add(x){this.append(x)},
         replaceChildren(){this.children=[]},setAttribute(){}}
}
const document={getElementById:k=>elements[k]??=element(),createElement:element};
function Option(text,value){return {text,value}}
for(let j=0;j<4;j++)document.getElementById('modes').append(element());
const src=fs.readFileSync('shoe_atlas.html','utf8').split('<script>')[1].split('</script>')[0];
vm.runInNewContext(src+`
let checked=0;
for(let option of el('select').children){
    if(option.disabled)continue;
    el('select').value=option.value;el('select').onchange();
    assert(rule===option.value && el('gallery').children.length);
    for(let [id,ds] of examples[rule]){
        assert(ds.length===size(rule));
        const atoms=new Set(scenes[id][1].map(d=>d.join(',')));
        assert(ds.every(d=>atoms.has(d.join(','))))
    }
    checked++;
}
for(let pick of el('picks').children){
    pick.onclick();
    el('gallery').children.at(-1).onclick();
    const images=[];
    for(let b of el('modes').children){b.onclick();images.push(el('mainImage').image.slice())}
    assert(images[0].includes(2));
    assert(!images[1].includes(2));
    assert(!images[2].includes(1))
}
console.log(checked,'rules tested')
`,{assert,document,Option,console});
