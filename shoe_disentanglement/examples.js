let out=[]
for(let [type,index,size] of [[1,7,-.6],[0,3,.6],[4,2,.6]]){
  goal.fill(0);goal[index]=size;choose(type);
  let row={type,index,size,style:style+1};
  fs.writeFileSync('base'+type+'.raw',$('before').bytes)
  for (let method of ['pca','refreshed','extended']){
     $('methods').value=method;show()
     fs.writeFileSync(method+type+'.raw',$('after').bytes)
     row[method]=current.y
  }
  console.log(type,row.extended[index])
  out.push(row)
}
fs.writeFileSync('examples.json',JSON.stringify(out,null,2))
