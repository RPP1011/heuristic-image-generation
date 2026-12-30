// Vector cut-paper figure. Distances below are in torso lengths.
// Shoulder, elbow, wrist, pelvis, knee and ankle pairs follow the nose.
function figure(program,index){
  const o=program.objects[index];
  const {scale:s,origin:[x,y],joints,contact,palette,complexion}=o.pose;
  const p=joints.map(([u,v])=>[(u-x)/s,(v-y)/s]);
  const mid=(a,b,t=.5)=>a.map((v,i)=>v*(1-t)+b[i]*t);
  const shoulder=mid(p[1],p[2]),hip=mid(p[7],p[8]);
  const angle=(a,b)=>Math.atan2(b[1]-a[1],b[0]-a[0]);
  const layer=()=>{
    const el=document.createElement('canvas');el.width=el.height=1024;
    const ctx=el.getContext('2d');ctx.translate(x,y);ctx.scale(s,s);return ctx;
  };
  const main=layer(),back=contact?.type==='straddle'?layer():null;
  const front=contact?.type==='grip'?layer():null;
  let c=main;
  const skin=['#f7be8c','#b96845','#86432e','#e59b6c','#9e583a'][complexion];
  const hair=['#392c33','#27212b','#201e29','#542c21','#291f28'][complexion];
  const pants=['#303d52','#2d3945','#233850','#374251','#393248','#263842'][palette];
  const shirt=o.color||['#c94c32','#18868a','#d6982c','#3e659b','#9d455d','#46816c'][palette];
  function circle(pt,r,color,ry=r,a=0){
    c.fillStyle=color;c.beginPath();c.ellipse(...pt,r,ry,a,0,Math.PI*2);c.fill();
  }
  function line(a,b,w,color){
    c.strokeStyle=color;c.lineWidth=w;c.lineCap='round';c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke();
  }
  function polygon(color,...pts){
    c.fillStyle=color;c.beginPath();c.moveTo(...pts[0]);
    for(const pt of pts.slice(1))c.lineTo(...pt);
    c.closePath();c.fill();
  }
  function limb(a,b,r,t,color){
    const u=angle(a,b),l=Math.hypot(b[0]-a[0],b[1]-a[1]);
    c.save();c.translate(...a);c.rotate(u);
    polygon(color,[0,-r],[l,-t],[l,t],[0,r]);
    circle([0,0],r,color);circle([l,0],t,color);
    c.beginPath();c.moveTo(0,r);c.lineTo(l,t);c.lineTo(l,t*.43);
    c.quadraticCurveTo(.48*l,.95*t,0,r*.15);c.fillStyle='#13203a26';c.fill();c.restore();
  }
  function leg(j){
    const a=p[7+j],k=p[9+j],f=p[11+j];
    limb(a,k,.161,.122,pants);limb(k,f,.123,.079,pants);
    const d=Math.max(-.65,Math.min(.56,angle(k,f)-Math.PI/2));
    c.save();c.translate(...f);c.rotate(d);
    line([0,-.04],[0,.045],.137,'#ebdbbb');
    polygon('#f4efe1',[-.089,.09],[.265,.09],[.26,.125],[-.092,.125]);
    polygon(hair,[-.09,.098],[-.08,-.016],[.053,-.026],[.119,.023],[.244,.048],[.27,.098]);
    line([.035,.018],[.083,.065],.017,'#ece0c5');line([.075,.025],[.115,.065],.015,'#ece0c5');
    c.restore();
  }
  function hand(j){
    const a=p[3+j],b=p[5+j];
    circle(mid(a,b,1.09),.098,skin,.068,angle(a,b));
    circle(b,.046,skin);
  }
  function arm(j){
    const a=p[1+j],e=p[3+j],b=p[5+j];
    limb(a,e,.108,.078,skin);limb(e,b,.081,.049,skin);
    limb(a,mid(a,e,.53),.127,.111,shirt);
    line(mid(a,e,.58),mid(a,e,.61),.19,'#18243322');hand(j);
    if(front&&j+5===contact.hand){
      const save=c;c=front;
      line([b[0]-.046,b[1]-.048],[b[0]+.035,b[1]-.024],.051,skin);
      circle([b[0]-.041,b[1]+.006],.045,skin,.065);
      c=save;
    }
  }
  function head(){
    const hx=shoulder[0]+Math.min(.41,Math.max(-.23,p[0][0]-shoulder[0]));
    const hy=shoulder[1]+Math.min(-.305,Math.max(-.43,p[0][1]-shoulder[1]));
    const a=Math.min(.52,Math.max(-.35,angle(shoulder,p[0])+Math.PI/2));
    const base=[hx-.081,hy+.03];
    limb(shoulder,base,.099,.094,skin);
    c.save();c.translate(hx-.074,hy);c.rotate(a);
    circle([-.024,-.048],.209,hair,.226);
    if(/woman|girl|lady/.test(o.term)){
      circle([-.193,-.171],.103,hair,.109);
      circle([-.248,-.083],.047,hair,.163,.37);
    }
    circle([.018,0],.166,skin,.21);
    polygon(skin,[.148,-.066],[.224,.029],[.142,.045]);
    circle([-.145,-.059],.071,hair,.143);
    circle([-.123,.011],.054,skin,.064);
    circle([-.006,-.166],.199,hair,.092,-.12);
    circle([-.09,-.109],.11,hair,.065,-.55);
    circle([.114,-.019],.014,hair,.022);
    line([.082,-.069],[.133,-.074],.016,hair);
    line([.099,.103],[.142,.099],.011,'#72382d');
    c.restore();
  }
  const near=contact?.hand===5?0:1;
  c=back||main;leg(0);arm(1-near);
  c.globalCompositeOperation='source-atop';c.fillStyle='#17213940';c.fillRect(-6,-6,12,12);
  c.globalCompositeOperation='source-over';c=main;
  leg(1);
  circle(hip,.292,pants,.175);
  const b=mid(shoulder,hip,.86);
  const width=Math.max(.225,Math.min(.385,.13+.36*Math.abs(p[1][0]-p[2][0])));
  c.save();c.translate(...shoulder);c.rotate(angle(shoulder,b)-Math.PI/2);
  c.fillStyle=shirt;c.beginPath();
  c.moveTo(-width,0);c.quadraticCurveTo(0,-.25,width,0);
  c.lineTo(.28,.91);c.quadraticCurveTo(0,1.023,-.29,.929);c.closePath();c.fill();
  polygon('#faf4de',[-width*.976,.213],[width*.976,.213],[width*.95,.282],[-width*.95,.282]);
  polygon('#2c22352c',[-width,.04],[-.28,.93],[-.108,.951],[-.185,.49]);
  c.restore();
  head();arm(near);
  return {canvas:main.canvas,args:[0,0],back:back?.canvas,front:front?.canvas};
}
