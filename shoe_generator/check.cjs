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
new Function("fs",code+`;(()=>{
      for(let c=0;c<6;c++){
        choose(c);let a=$('save').href;
        $('next').click();if(a===$('save').href)throw Error('next');
        $('seed').value=123;reset();if(a!==$('save').href)throw Error('seed');
        $('z').value=2;$('z').oninput();if(a===$('save').href)throw Error('axis');
        $('reset').click();if(a!==$('save').href)throw Error('reset');
        $('texture').click();if(a===$('save').href)throw Error('noise');
        $('detail').click();if(active.trace.some(t=>t.reg||t.t))throw Error('bypass');
        $('detail').click();$('texture').click();
        if(a!==$('save').href)throw Error('restore');
        for(let i=0;i<4096;i++){
          let q=active.trace[i];
          for(let j=0;j<3;j++)if(!(Math.abs(clip(q.base[j]+q.reg+q.t)-active.out[i*3+j])<.000001))throw Error('trace')
        }
      }
      return document.body.scrollWidth
    })();
console.log("passed")
for(let c=0;c<6;c++){
 choose(c);
 for(let i=0;i<3;i++){
  $('axis').value=i;display();
  let info=['left','zero','right'].map(id=>{
   let b=$(id).pixels,n=0,r=0,g=0,bl=0,x0=64,y0=64,x1=0,y1=0;
   for(let p=0;p<4096;p++)if(Math.min(b[p*4],b[p*4+1],b[p*4+2])<220){
     let x=p%64,y=p>>6;
     x0=Math.min(x,x0);x1=Math.max(x,x1);y0=Math.min(y,y0);y1=Math.max(y,y1);
     n++;r+=b[p*4];g+=b[p*4+1];bl+=b[p*4+2]
   }
   return [x1-x0+1,y1-y0+1,n,Math.round(r/n),Math.round(g/n),Math.round(bl/n)].join(' ')
  })
  console.log(names[c],style+1,i+1,info)
 }
}
`)(fs)
