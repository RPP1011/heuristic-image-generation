// Rank matches from the existing training-caption lexicon. Never call these
// scores probabilities. Always disclose the reduced prompt before using it.
function suggest(text, engine, phrases) {
  const words=text.toLowerCase().match(/[a-z]+|[0-9]+/g)||[];
  const {lex,numbers,colors}=engine;
  const matches=[];
  for(let i=0;i<words.length;i++)for(let j=i+1;j<=Math.min(i+3,words.length);j++){
    const term=words.slice(i,j).join(' ');
    if(term==='orange' && Object.hasOwn(lex,words[j]))continue;
    const [label,weight]=Object.hasOwn(lex,term)?[lex[term],1]:
      Object.hasOwn(phrases,term)?phrases[term]:[];
    if(label)matches.push({i,j,term,label,weight});
  }
  matches.sort((a,b)=>b.weight-a.weight || (b.j-b.i)-(a.j-a.i) || a.i-b.i);
  const chosen=[];
  for(const m of matches){
    if(chosen.some(s=>s.label===m.label || (s.i<m.j&&m.i<s.j))) continue;
    chosen.push(m);
    if(chosen.length===4)break;
  }
  if(!chosen.length)return null;
  chosen.sort((a,b)=>a.i-b.i);
  const items=[],evidence=[];
  let end=0,rel='and';
  for(const m of chosen){
    const before=words.slice(Math.max(end,m.i-3),m.i).reverse();
    const color=before.find(w=>Object.hasOwn(colors,w));
    const count=before.find(w=>Object.hasOwn(numbers,w)||/^[1-4]$/.test(w));
    const copies=count?numbers[count]||Number(count):1;
    for(let k=0;k<copies&&items.length<4;k++)items.push((color?color+' ':'')+m.label);
    evidence.push(m);
    end=m.j;
    if(items.length===4)break;
  }
  if(chosen.length===2&&items.length===2){
    const middle=words.slice(chosen[0].j,chosen[1].i).join(' ');
    rel=middle.match(/\b(left of|right of|above|below|under|over)\b/)?.[1]||rel;
  }
  return {prompt:items.join(' '+rel+' '),evidence};
}
if(typeof module!=='undefined')module.exports=suggest;
