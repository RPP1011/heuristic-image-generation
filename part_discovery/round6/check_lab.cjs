// Headless arithmetic and interaction test with minimal DOM stand-ins. No browser dependency.
const fs=require('fs'),{createCanvas,loadImage}=require('@napi-rs/canvas')
const body=fs.readFileSync(process.argv[2]||'vehicle_lab.html','utf8').split('<script>')[1].split('</script>')[0]
const elements={preview:createCanvas(176,112),sliders:{appendChild(){}},method:{value:'recur0'},ctrl:{checked:false}}
const document={getElementById(k){return elements[k]??(elements[k]={})},createElement(){return {querySelector(){return {nextElementSibling:{}}}}}}
const check=new Function('document','return (async()=>{'+body+`
 const cases=[]
 for (let k of Object.keys(info)) for(let control of [false,true]){
   $('method').value=k;$('ctrl').checked=control;change();$('reset').onclick()
   let first=out.data.slice()
   $('mean').onclick()
   if(first.every((v,i)=>v===out.data[i]))throw Error('mean')
   $('draw').onclick()
   sliders[0].value=1.2;sliders[0].oninput()
   if(z[0]!==1.2)throw Error('slider')
   cases.push([k,control,first,$('gallery').src,$('mask').src])
 }
 return cases
})()`)
;(async()=>{
for (const [k,flag,a,url,masked] of await check(document)){
 let image=await loadImage(url),mask=await loadImage(masked)
 if (image.width!==704||image.height!==448||mask.width!==704||mask.height!==112)throw Error('size')
 let g=createCanvas(176,112).getContext('2d')
 g.drawImage(image,0,0);let pixels=g.getImageData(0,0,176,112).data
 let sum=0
 for(let i=0;i<a.length;i+=4)sum+=Math.abs(a[i]-pixels[i])
 console.log(k,flag,sum/(176*112))
 if(sum/(176*112)>.1)throw Error('drift')
}
})()
