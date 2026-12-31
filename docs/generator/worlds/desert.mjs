import { Part, mix } from "../draw.mjs";
import { stream } from "../random.mjs";
import { atmosphere, glint } from "./atmosphere.mjs";

function balloon(p, i, origin, scale, paint, c, fromRight) {
  const a = new Part(p, "balloon_"+i,origin,scale,fromRight);
  const ink = mix(c.ink,"502a34",0.42);
  const cream = c.night ? "aeced7" : "fff2bc";
  const gold = c.night ? "ed995f" : "ffa634";
  // The stripes, diamonds and gold trim all follow the same meridians.
  const radius = [[-38,0],[-37,9],[-34,18],[-29,26],[-22,32],[-14,36],
    [-6,37.5],[2,37],[10,35],[17,31.5],[25,26],[32,20],[39,14],[44,9],[47,7]];
  const cut = (r,j) => Math.sin(Math.PI*(j/9-0.5))*r;
  const contour = (u,v,y,h) => [
    [u,y],[u+(v-u)*0.47,y+h],[v,y],
  ];
  for (let j=0; j<9; j++) {
    const left = radius.map(([y,r])=>[cut(r,j),y]);
    const right = radius.map(([y,r])=>[cut(r,j+1),y]);
    const panel = [...left,...right.reverse()];
    const stripe = j%2 === 0 ? paint : cream;
    const top = mix(stripe,"ffffd9",0.22);
    const shade = mix(stripe,ink,0.24+0.42*j/8);
    const highlight = 1.2*Math.exp(-(((j-2)/2)**2));
    const glow = [31,23,11].map(v=>Math.round(v*highlight));
    a.shape(panel,top,{to:shade,grain:3, name:"panel_"+(j+1),
      spots:{light:[cut(37,j+0.5),-12,12,18,glow]}});
    const seam = left.map(([x,y])=>[x+0.31,y]);
    a.shape([...left,...seam.reverse()],mix(stripe,ink,0.29));
    const mid = cut(37.4,j+0.5);
    const diamond = [
      [mid,-5], [cut(36.5,j+0.85),2], [mid*0.94,9], [cut(36.5,j+0.15),2],
    ];
    a.shape(diamond,mix(j%2===0 ? cream : paint, ink, j*0.046));
    const x0 = cut(26,j), x1 = cut(26,j+1);
    a.shape([...contour(x0,x1,25,1.7),...contour(x0*0.86,x1*0.86,28.8,1.7).reverse()],
      mix(gold,ink,j*0.035));
  }
  a.oval(0,-37.3,7,1.1,ink);
  a.shape([[-9,44],[9,44],[6,49],[-6,49]],ink);
  for (const x of [-6,-3,3,6]) a.stroke(x,48,0.71*x,56,0.54,ink);
  a.shape([[-1.8,51],[0,45],[1.8,51],[0,52]],"ffcb52");
  a.shape([[-4.9,55],[4.9,55],[4.1,62],[-4,62]],"cc783a",{to:ink, side:true, name:"basket"});
  a.rect(-5.3,54.4,5.3,55.8,ink);
  for(const y of [57,58.3,59.6,60.9]) a.rect(-4,y,4,y+0.32,mix(gold,ink,0.37));
  a.rect(0,56,0.74,62,ink);
}

function mesa(a,r,x,base,w,h,light,shadow) {
  const pt=(u,v)=>[x+w*u,base-h*v];
  const slope = [[-1.9,0],[-0.97,0.24],[-0.56,0.29],[-0.53,0.51],[-0.4,0.56],
    [-0.35,0.89],[-0.25,0.92],[-0.24,1],[0.31,1],[0.32,0.94],[0.43,0.91],
    [0.43,0.58],[0.52,0.51],[0.54,0.4],[0.69,0.36],[0.83,0.24],[1.4,0.14],[2,0]];
  a.shape(slope.map(([u,v])=>pt(u,v)),light,{to:mix(light,shadow,0.62), grain:4});
  a.shape([[0.05,1],[0.05,0.86],[0.13,0.74],[0.09,0.6],[0.2,0.34],[-0.21,0.19],
    [0.17,0.17],[-0.27,0],...slope.slice(8).reverse()].map(([u,v])=>pt(u,v)),
    shadow,{to:mix(light,shadow,0.72),grain:4});
  for (let i=0; i<11; i++) {
    const u = r.uniform(-0.34,0.38);
    const end = r.uniform(0.21,0.74);
    const tint = mix(light,shadow,r.random());
    a.shape([pt(u,0.9),pt(u+0.04,0.88),pt(u+0.04,end),pt(u-0.02,end-0.04)],tint);
  }
  for (const h of [0.26,0.32,0.53,0.84]) {
    const u = h<0.5 ? 0.56 : 0.35;
    a.shape([pt(-u,h),pt(u,h),pt(u*0.8,h-0.03),pt(-u*0.74,h-0.02)],mix(light,shadow,0.41));
  }
}

function canyon(p,spec,c) {
  const a = new Part(p,"canyon");
  const r = stream(spec.seed,"canyon");
  const light = c.night ? "716896" : "ee8845";
  const dark = c.night ? "2d2859" : "993847";
  const dust = c.night ? "414575" : "ffb363";
  const floor = 192;
  const ridge = Array.from({length:40},(_,i)=>[-5+7*i,r.uniform(150,170)+13*Math.sin(i*0.26)]);
  a.shape([...ridge,[264,200],[-4,200]],mix(dark,c.cloud,0.6),{to:dust,grain:5});
  mesa(a,r,119,182,22,31,mix(light,c.cloud,0.39),mix(dark,c.cloud,0.48));
  mesa(a,r,148,179,15,39,mix(light,c.cloud,0.37),mix(dark,c.cloud,0.39));
  mesa(a,r,11,floor,48,71,light,dark);
  mesa(a,r,58,floor,21,49,light,dark);
  mesa(a,r,225,floor,41,52,light,dark);
  mesa(a,r,252,floor,17,71,light,dark);
  a.rect(-4,floor,260,260,dust,{to:dark,grain:5,name:"sand"});
  for(let j=0;j<55;j++) {
    const y=r.uniform(floor,240);
    glint(a,r.uniform(0,256),y,r.uniform(2,24),r.uniform(0.6,2.1),mix(light,dark,r.random()));
  }
  a.shape([[-5,180],[48,185],[75,194],[116,202],[46,199],[-5,215]],
    dark,{to:mix(c.ink,dark,0.65),grain:4});
  a.shape([[260,167],[227,175],[201,197],[137,206],[210,205],[260,199]],dark,
    {to:mix(c.ink,dark,0.67),grain:4});
  // A switchback picks up the light from the sky as it descends the valley.
  a.shape([[112,192],[120,193],[150,196],[159,201],[117,210],[98,216],[139,222],
    [190,228],[206,242],[191,261],[132,261],[176,242],[166,235],[95,222],
    [84,217],[106,208],[151,200],[145,197]],mix(dust,c.disk,0.57),
    {to:light,grain:4,name:"trail"});
}

function cactus(a, r, x, y, h, c) {
  const w = h*0.057;
  const green = c.night ? "216878" : "327663";
  const shade = mix(c.ink,green,0.12);
  const arm = (u,v,w,h) => {
    a.rect(u-w,v-h,u+w,v,green,{to:shade,side:true,grain:3});
    a.oval(u,v-h,w,w*1.16,green,{to:shade,side:true});
    a.rect(u-w*0.49,v-h+1,u-w*0.29,v,mix(c.haze,green,0.42));
  };
  for (const d of [-1,1]) {
    const u=x+d*w*r.uniform(3.2,4.2), v=y-h*r.uniform(0.35,0.57);
    const reach = h*r.uniform(0.17,0.31);
    a.stroke(x,v,u,v,w*1.4,shade);
    a.oval(u,v,w*0.73,w*0.72,shade);
    arm(u,v,w*0.72,reach);
    for (let j=0;j<3;j++) a.oval(u+j-1,v-reach-w*0.9-j%2,0.88,1.2,"ef6940");
  }
  arm(x,y,w,h);
  for (let k=1; k<11; k++) {
    const v=y-h*k/11;
    a.stroke(x-w*0.8,v,x-w-0.84,v-0.92,0.36,c.disk);
  }
}

function desertForeground(p, spec, c) {
  const r = stream(spec.seed,"agave");
  for (const d of [0,1]) {
    const a = new Part(p,"desert_edge_"+d,[256*d,0],1,!!d);
    a.shape([[-4,206],[24,198],[51,211],[72,228],[96,237],[124,260],[-4,265]],c.ink,
      {to:"1e1735",grain:5});
    cactus(a,r,27,216,d ? 45 : 64,c);
    cactus(a,r,56,229,d ? 34 : 23,c);
    for (let i=0;i<4;i++) {
      const x=9+i*25, y=225+i*9;
      for (let k=-3; k<=3; k++) {
        const w = k*5.1, h=r.uniform(14,27)-Math.abs(k)*3;
        a.shape([[x,y],[x+w*0.37-3,y-h*0.51],[x+w,y-h],[x+w*0.54+2,y-h*0.41]],
          c.night ? "577b8e" : "6f9660",{to:c.ink});
      }
      a.oval(x,y+1,11,5,c.ink);
    }
    a.shape([[-4,224],[42,230],[64,244],[125,261],[-4,261]],"17132e");
  }
}

export function desert(p,spec,color) {
  const {count,title,side} = spec.resolved;
  const r = stream(spec.seed,"balloons");
  const right = side === "right";
  const c = atmosphere(p,spec,186,right ? 90 : 166,126,24);
  canyon(p,spec,c);
  desertForeground(p,spec,c);
  const leadX = count < 3 ? r.uniform(153,190) : 179;
  const leadY = title ? 104 : r.uniform(62,96);
  const slots = [[leadX,leadY,1.02],[68,title ? 84 : 58,0.53],
    [112,title ? 81 : 66,0.36],[27,102,0.24]];
  for (const [i,[x,y,s]] of slots.slice(0,count).entries()) {
    const u = x+r.uniform(-5,5), scale = s*r.uniform(0.93,1.08);
    const origin = [right ? u : 256-u,y+r.uniform(-5,5)];
    const paint = color ?? ["df3525","175e77","e6721c","9f324d"][i];
    balloon(p,i+1,origin,scale,paint,c,!right);
  }
}
