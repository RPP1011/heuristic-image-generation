const fs=require('fs'),{loadImage}=require('@napi-rs/canvas')
const body=fs.readFileSync(process.argv[2]||'part_controls.html','utf8').split('<script>')[1].split('</script>')[0]
const elements={set:{value:'full'}}
const document={getElementById(k){return elements[k]??(elements[k]={setAttribute(){}})}}
const run=new Function('document','loadImage','return (async()=>{'+body+`
let count=0
for(let k of keys){
 el(k).onclick()
 for(let m of ['full','raw','six','warp']){
 el('set').value=m;el('set').onchange()
 if(!D[k][m]){if(el('set').value!=='full')throw Error('fallback');continue}
 for(let j=0;j<16;j++){
   el('slide').value=j+1;el('slide').oninput()
   if(idx!==j||el('after').src!==D[k][m][j].pic)throw Error('draw selection')
   for(let uri of [el('before').src,el('after').src,D[k][m][j].delta]){
     const img=await loadImage(uri)
     if(img.width!==176||img.height!==112)throw Error('dimensions')
   }
   el('diff').onclick()
   if(el('after').src!==D[k][m][j].delta)throw Error('difference')
   el('diff').onclick();count++
 }
 }
}
el('next').onclick();if(idx!==0)throw Error('next')
el('prev').onclick();if(idx!==15)throw Error('prev')
console.log(count,'viewer states passed')
})()`)
run(document,loadImage)
