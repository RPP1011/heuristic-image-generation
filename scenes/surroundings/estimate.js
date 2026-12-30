// Count training caption votes for the material underneath and behind the principal object.
// No other annotations or inferred image tags are required at inference.
function surfaceEstimator(scenes,surface){
  const {terms,postings,frames}=scenes;
  const bytes=Uint8Array.from(atob(surface.mapping),c=>c.charCodeAt(0));
  if(bytes.length!==frames.length)throw Error('Mismatched frame and surface datasets');
  const index=new Map(terms.map((t,i)=>[t,i]));
  const sides=[surface.base,surface.back];
  const hist=()=>[new Float64Array(13),new Float64Array(13)];
  const global=hist(),co=new Float64Array(169),byTerm=new Map();
  for(const v of bytes){co[v]++;global[0][Math.floor(v/13)]++;global[1][v%13]++}
  const prior=global.map(a=>{
    const sum=bytes.length-a[0];
    return a.map(n=>n/sum);
  });
  function table(term){
    if(byTerm.has(term))return byTerm.get(term);
    const votes=hist(),ids=postings[index.get(term)];
    if(!ids)return null;
    for(const word of ids){
      const val=bytes[word>>2],weight=1+.32*(word&3);
      votes[0][Math.floor(val/13)]+=weight;
      votes[1][val%13]+=weight;
    }
    const data=votes.map((a,k)=>{
      const total=a.slice(1).reduce((v,x)=>v+x,0);
      const lift=Array.from(a,(v,j)=>Math.log((v+18*prior[k][j])/((total+18)*prior[k][j])));
      return {n:ids.length,lift};
    });
    byTerm.set(term,data);return data;
  }
  const compat=Array.from(co,(n,i)=>{
    const a=Math.floor(i/13),b=i%13;
    if(!a||!b)return 0;
    const expected=global[0][a]*global[1][b]/bytes.length;
    return Math.max(-2.5,Math.min(2.5,Math.log((n+3)/(expected+3))));
  });
  function estimate(text){
    const w=text.toLowerCase().match(/[a-z0-9]+/g)||[];
    const tokens=[...new Set([...w,...w.slice(1).map((t,i)=>w[i]+' '+t)])];
    const cues=[];
    for(const term of tokens){
      const a=table(term);
      if(a)cues.push([term,a]);
    }
    const lists=sides.map((names,k)=>names.map((name,i)=>{
      const j=i+1;
      const factors=cues.map(([term,r])=>{
        const a=r[k];
        const score=a.lift[j]*(term.includes(' ')?.54:1)*Math.sqrt(a.n/(a.n+45));
        return [term,score,a.n];
      }).sort((a,b)=>b[1]-a[1]);
      // Correlated caption terms should not count as independent observations.
      let pos=0,neg=0,score=Math.log(prior[k][j]);
      for(const [,v] of factors){
        if(v>0)score+=v*(pos++===0?1.38:pos<=3?.53:.13);
      }
      for(const [,v] of factors.reverse()){
        if(v<0)score+=v*(neg++===0?.67:.13);
      }
      return {name,j,score,positive:factors.reverse().filter(a=>a[1]>.01).slice(0,3),
              negative:factors.filter(a=>a[1]<-.01).slice(-2)};
    }).sort((a,b)=>b.score-a.score));
    let best=null;
    for(const a of lists[0])for(const b of lists[1]){
      const adjustment=.37*compat[13*a.j+b.j],score=a.score+b.score+adjustment;
      if(!best||best.score<score)best={base:a.name,back:b.name,score,adjustment};
    }
    return {...best,choices:lists.map(a=>a.slice(0,3))};
  }
  return {estimate,prior:prior.map((p,k)=>sides[k][p.indexOf(Math.max(...p.slice(1)))-1])};
}
if(typeof module!=='undefined')module.exports=surfaceEstimator;
