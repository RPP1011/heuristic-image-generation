const assert=require('node:assert/strict'),elements={};
function element(){
 return {value:'0',children:[],append(v){this.children.push(v)},setAttribute(){},removeAttribute(k){delete this[k]},
    getContext(){return {createImageData:s=>({data:new Uint8ClampedArray(s*s*4)}),putImageData:x=>this.pixels=x.data}},
    toDataURL(){return Buffer.from(this.pixels).toString('base64')}}
}
const document={getElementById:id=>elements[id]??=element(),createElement:element};
for(const [k,v] of Object.entries({seedA:'123',seedB:'125',material:'-1',scope:'16',amount:'.6'}))document.getElementById(k).value=v;
