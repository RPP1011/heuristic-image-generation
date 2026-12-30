for(let [c,i] of [[1,0],[1,1],[0,1]]){
 choose(c);$('axis').value=i;display();
 for(let id of ['left','zero','right'])fs.writeFileSync('pc'+c+i+id+'.rgba',$(id).pixels)
}
