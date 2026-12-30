// DOM stand-ins test saved gallery controls and image dimensions.
const fs=require('fs'),{loadImage}=require('@napi-rs/canvas')
const js=fs.readFileSync(process.argv[2]||'latent_capacity.html','utf8').split('<script>')[1].split('</script>')[0]
const items={method:{value:'tree_indexed'},predictType:{value:'predicted'},genType:{value:'conditional'}}
const document={getElementById(id){return items[id]??(items[id]={style:{},setAttribute(){},value:''})}}
const run=new Function('document','loadImage','return (async()=>{'+js+`
let count=0
async function verify(){
 const pics=[...$('grid').innerHTML.matchAll(/src="(data:image[^"]+)"/g)]
 if(pics.length!==12)throw Error('gallery')
 for(let a of pics){let im=await loadImage(a[1]);if(im.width!==128||im.height!==128)throw Error('dimensions')}
 count++
}
for(let n of ['tree','cos','tree_indexed','cos_indexed','full']){
 $('method').value=n;$('method').onchange()
 for(let k of budgets){
    if(n==='full'&&k>1024)continue
    $('budget').value=k;$('budget').onchange();await verify()
 }
}
$('orig').onclick();await verify()
$('predict').onclick()
for(let name of ['predicted','raw','original','simple']){$('predictType').value=name;$('predictType').onchange();await verify()}
$('generate').onclick()
for(let name of ['independent','conditional']){$('genType').value=name;$('genType').onchange();await verify()}
console.log(count,'views passed')
})()`)
run(document,loadImage)
