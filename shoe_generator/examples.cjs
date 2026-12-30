const fs=require('fs'),elements={}
function make(tag){
  return {children:[],dataset:{},value:'0',checked:true,classList:{toggle(){}},
    set innerHTML(s){this.value='0'},append(b){this.children.push(b)},replaceChildren(){this.children=[]},
    click(){if(this.onclick)this.onclick();else {this.checked=!this.checked;this.onchange()}},setAttribute(){},
    getContext(){return {createImageData:(s)=>({data:new Uint8ClampedArray(s*s*4)}),putImageData:(x)=>this.pixels=x.data}},
    toDataURL(){return Buffer.from(this.pixels).toString('base64')}}
}
global.document={getElementById:id=>elements[id]??=make(),createElement:make,body:{scrollWidth:0}}
document.getElementById('seed').value=123
let code=fs.readFileSync('shoe_lab.html','utf8').split('<script>')[1].split('</script>')[0]
new Function('fs',code+fs.readFileSync('temp.js','utf8'))(fs)
