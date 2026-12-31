const scaleNames = ['Original','Contrast','2-cell slope','4-cell slope','1-cell group','2-cell group','4-cell group']
const places=[4096,256,16,1], gaps=[1,2,4]
const argmax=a=>a.indexOf(Math.max(...a))
const sum=a=>a.reduce((s,x)=>s+x,0)
const percent=x=>(100*x).toFixed(1)+'%'
const groupCells=r=>[0,r,32*r,33*r].map(offset=>(selected&~(33*r))+offset)
const corners=()=>groupCells(gaps[+$('span').value])
let clipboard=null, latest=null
function predict(){
 const color=code.map(v=>v.slice(0,3).map(a=>Math.fround(a*Math.fround(255/31))))
 const g=color.map(c=>Math.fround(Math.fround(Math.fround(c[0]+c[1])+c[2])/3))
 const slopes=(i,r)=>{
  const y=i>>5,x=i%32
  return [g[i-Math.min(x,r)],g[i+Math.min(31-x,r)],g[i-32*Math.min(y,r)],g[i+32*Math.min(31-y,r)]]
 }
 const contexts=[]
 const keys=color.map((v,i)=>{
  const [l,h,u,d]=slopes(i,1)
  const x=Math.fround((h-l)/2),y=Math.fround((d-u)/2)
  const z=Math.fround(g[i]-Math.fround(Math.fround(Math.fround(l+h)+u)+d)/4)
  contexts.push((Math.round(Math.atan2(y,x)*4/Math.PI)+8)%8+8*[3,12,32].filter(t=>Math.hypot(x,y)>=t).length+32*[-13,0,13].filter(t=>z>=t).length)
  const a=[...v.map(t=>t/64),x/20,y/20,z/20,code[i][4]/2.5]
  for(let r of [2,4]){
   const [l,h,u,d]=slopes(i,r)
   a.push((h-l)/75,(d-u)/75)
  }
  return a
 })
 const prior=m.prior[contexts[selected]],heads=[],maps=[]
 for(let dims of [6,7,9,11]){
  const s=keys.map((k,i)=>{
   if(i===selected||!code[i][4])return -Infinity
   let distance=0
   for(let j=0;j<dims;j++)distance+=(k[j]-keys[selected][j])**2
   return -distance/m.temp
  })
  const peak=Math.max(...s),w=s.map(v=>v===-Infinity?0:Math.exp(v-peak)),total=sum(w)
  const votes=Array(256).fill(0)
  if(total)w.forEach((v,i)=>votes[code[i][3]]+=v/total)
  const blend=total?(dims===6?m.alpha:1):0
  heads.push(prior.map((p,i)=>(1-blend)*p+blend*votes[i]))
  maps.push(w.map(x=>total?x/total:0))
 }
 const groups=gaps.map((r,j)=>{
  const cells=groupCells(r),slot=cells.indexOf(selected)
  const family=cells.map(i=>m.group[code[i][3]])
  const start=sum(family.map((f,k)=>k===slot?0:f*places[k]))
  const freq=m.marginals[j][slot]
  const counts=freq.map((_,k)=>m.tables[j][start+k*places[slot]])
  const supported=cells.every(i=>i===selected||code[i][4]>0)
  const adjusted=prior.map((p,i)=>{
   const k=m.group[i]
   return p*(counts[k]+32*freq[k])/freq[k]
  })
  const norm=sum(adjusted)
  heads.push(supported?adjusted.map(v=>v/norm):prior)
  return {cells,family,counts,supported,slot}
 })
 const ids=groupCells(1).filter(i=>i!==selected&&code[i][4])
 const hand=prior.map((v,j)=>ids.length ? .75*v+.25*ids.filter(i=>code[i][3]===j).length/ids.length:v)
 const multi=prior.map((_,i)=>sum(heads.map((h,j)=>m.weights[j]*h[i])))
 return {heads,maps,groups,hand,multi,original:heads[0]}
}

function attention(){
 latest=predict()
 const {heads,maps,groups}=latest
 const weights=maps[+$('head').value], max=Math.max(...weights)||1
 const ctx=$('map').getContext('2d')
 weights.forEach((v,i)=>{
  const s=Math.sqrt(v/max)
  ctx.fillStyle='rgb('+[20+224*s,42+165*s,40+65*s].join(',')+')'
  ctx.fillRect(i%32*12,Math.floor(i/32)*12,12,12)
 })
 $('list').textContent=weights.map((v,i)=>[v,i]).filter(t=>t[0]).sort((a,b)=>b[0]-a[0]).slice(0,3).map(([v,i])=>'Row '+Math.floor(i/32)+' col '+i%32+'   #'+code[i][3]+'   '+(100*v).toFixed(2)+'%').join('\n') || 'No active sources'
 const probs=latest[$('method').value]
 best=argmax(probs)
 $('explain').textContent='Pattern #'+best+' leads with '+percent(probs[best])+' probability. Predict replaces only the ID.'
 const group=groups[+$('span').value]
 $('members').replaceChildren(...group.cells.map((i,k)=>{
  const b=document.createElement('button')
  b.className=i===selected?'dark':''
  b.textContent='#'+code[i][3]+' · F'+group.family[k]+(code[i][4]?'':' (off)')
  b.onclick=()=>{selected=i;draw()}
  return b
 }))
 const n=sum(group.counts),f=argmax(group.counts)
 $('support').textContent=group.supported&&n?
  'With the other three families fixed, F'+f+' filled this slot in '+group.counts[f].toLocaleString()+' of '+n.toLocaleString()+' training groups.':
  'An inactive neighbor or unseen group leaves only the local prediction at this scale.'
 $('contributions').replaceChildren(...heads.map((h,i)=>{
  const row=document.createElement('div')
  row.className='row'
  const label=document.createElement('span'),read=document.createElement('output')
  label.textContent=scaleNames[i]
  read.textContent=percent(m.weights[i])+' × '+percent(h[argmax(latest.multi)])
  row.append(label,read)
  return row
 }))
 $('leader').textContent='Weight × vote for #'+argmax(latest.multi)
 const r=m.rules[code[selected][3]], [kind,angle,t,k]=r.form
 $('fit').textContent=kind+' · '+angle+'°'
 const eq={ramp:'u',edge:'tanh('+k+' × (u − '+t+'))',ridge:'exp(−'+k+' × (u − '+t+')²)',wave:'cos(π × '+k+' × u / 4 + '+t+'°)'}
 $('formula').textContent=eq[kind]
 $('score').textContent='Full R² '+r.fit.toFixed(2)+'   |   withheld R² '+r.omitted.toFixed(2)
 $('formulaNote').textContent='u is distance along the angle. Center and normalize the sampled formula, multiply by '+r.gain.toFixed(2)+' and add '+r.offset.toFixed(3)+'. '+(r.omitted<0?'Here the mean beats the rule on hidden pixels.':'A higher withheld score indicates a more reliable fit.')
 const cells=group.cells
 const view=$('view').getContext('2d')
 view.strokeStyle='#13e9bc';view.lineWidth=2
 for(const i of cells)if(i!==selected)view.strokeRect(i%32*12+1,Math.floor(i/32)*12+1,10,10)
}
function transfer(patterns,label){
 const before=decode().getContext('2d').getImageData(0,0,128,128).data
 const cells=corners()
 cells.forEach((i,j)=>{code[i][3]=patterns[j][0];code[i][4]=patterns[j][1]})
 const after=decode().getContext('2d').getImageData(0,0,128,128).data
 let changed=0,outside=0
 for(let i=0;i<16384;i++){
  if([0,1,2].some(k=>before[4*i+k]!==after[4*i+k])){
   changed++
   if(!cells.includes(Math.floor(i/512)*32+Math.floor((i%128)/4)))outside++
  }
 }
 $('effect').textContent=label+' · '+changed+' pixels changed · '+outside+' outside the four cells'
 draw()
}
$('copy').onclick=()=>{
 clipboard=corners().map(i=>code[i].slice(3))
 $('paste').disabled=false
 $('effect').textContent='Copied '+clipboard.map(v=>'#'+v[0]).join(' / ')+'. Choose a destination cell or sample.'
}
$('paste').onclick=()=>transfer(clipboard,'Pasted')
$('stamp').onclick=()=>transfer(m.stamp.map(i=>[i,8]),'Stamped')
for(let id of ['span','head','method'])$(id).onchange=()=>draw()
