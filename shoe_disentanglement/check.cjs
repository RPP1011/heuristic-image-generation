const fs=require('fs'),assert=require('assert');
const els={};
function stub(){
 return {value:'0',children:[],dataset:{},classList:{toggle(){}},append(b){this.children.push(b)},removeAttribute(k){delete this[k]},
  getContext(){return {createImageData:(s)=>({data:new Uint8ClampedArray(s*s*4)}),putImageData:(x)=>this.bytes=x.data}},
  toDataURL(){return Buffer.from(this.bytes).toString('base64')}}
}
global.document={getElementById:id=>els[id]??=stub(),createElement:stub};
document.getElementById('seed').value='123';document.getElementById('methods').value='refreshed';
const src=fs.readFileSync('shoe_controls.html','utf8').split('<script>')[1].split('</script>')[0]
new Function('assert','fs',src+`
console.log('Default',style, current.y)
for(let c=0;c<6;c++){
 choose(c);
 assert(active===undefined)
 const v=$('save').href;show();assert(v===$('save').href);
 assert(current.y.every(Number.isFinite));
 for(const key of ['rotation','linear','pca','adaptive','refreshed','extended']){
    $('methods').value=key;show();
    assert(current.y.every(Number.isFinite));
    assert(Math.hypot(...current.h)<=3.000001)
 }
 $('reset').onclick();show();assert($('before').toDataURL()===$('after').toDataURL());
 $('amount').value=1;show();assert($('before').toDataURL()!==$('after').toDataURL());
 $('amount').value=0;
 change(7,-.6);change(3,.3);change(12,.2);show();change(12,0);
 assert(current.y.every(Number.isFinite));
 change(3,0)
}
console.log('All controls passed')
`)(assert,fs)
