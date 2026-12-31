import { Part, mix } from "../draw.mjs";
import { stream } from "../random.mjs";
import { atmosphere, glint } from "./atmosphere.mjs";

function district(p, spec, c, horizon, layer) {
  const a = new Part(p, "blocks_" + layer, [0,horizon]);
  const r = stream(spec.seed, "buildings_" + layer);
  const fog = [0.69,0.41,0.1][layer];
  const base = mix(c.ink, c.night ? "8c7ac2" : c.cloud, fog);
  const windows = [c.disk, "f98859","88dcd6","f8c979"];
  let x = -5;
  while (x < 256) {
    const w = r.uniform(8,17) * (1+layer*0.2);
    const top = -r.uniform(14, spec.resolved.title ? [50,39,26][layer] : [71,56,31][layer]);
    const color = mix(base,c.ink,r.uniform(0,0.42));
    const light = mix(color,r.choice(windows),0.37+0.16*layer);
    a.rect(x,top,x+w,1,color,{to:mix(base,c.haze,0.12), grain:3});
    a.rect(x+w*0.72,top,x+w,0,mix(color,c.ink,0.44));
    if (r.random()<0.7) {
      a.rect(x+2,top-r.uniform(1.5,5),x+w-3,top,color);
      if (r.random()<0.4) a.stroke(x+4,top-12,x+4,top,0.65,color);
    }
    const d = r.uniform(2.2,4.1);
    const strips = r.random() < 0.65;
    if (strips) {
      for (let y=top+2;y<-2;y+=d) {
        if (r.random() < 0.5) continue;
        const u = r.uniform(0.7,w*0.4);
        a.rect(x+u,y,x+u+r.uniform(1.9,w*0.41),y+0.86,light);
      }
    } else {
      for (let u=1.5;u<w*0.7;u+=d*0.87) {
        a.rect(x+u,top+2.4,x+u+0.8,top+r.uniform(0.45,0.94)*(-top),light);
      }
    }
    x += w - r.uniform(0,2);
  }
}

function tower(p, index, shape, seed, side, c, horizon) {
  const { x, height: h, width, color } = shape;
  const a = new Part(p, "tower_" + index,[x,horizon],1,side === "left");
  const r = stream(seed,"tower_"+index);
  const w = width/2;
  const edge = mix(color, c.disk, 0.6);
  const dark = mix(color, c.ink, 0.77);
  const light = c.night ? "ffe9a1" : "fff1c7";
  const top = -h;
  // Stepped setbacks, crown, antenna and one lit facade share a structural grid.
  const setback = index%2 === 1;
  if (setback) {
    a.stroke(0,top-21,0,top,0.93,edge);
    a.stroke(0,top-15,0,top,1.94,light);
    a.oval(0,top-21,0.93,0.93,"ff673c");
    a.shape([[-w*0.49,top],[-w*0.36,top-7],[0,top-14],[w*0.36,top-7],[w*0.49,top]],edge,
      {to:color, grain:2, name:"crown"});
    for (const s of [-1,0,1]) a.stroke(s*w*0.18,top-8,s*w*0.23,top+1,0.9,dark);
    for (let i=0;i<3;i++) {
      const u = w*(0.51+i*0.18);
      const y = top-2+i*4.3;
      a.rect(-u,y,u,y+5.5,color,{to:dark,side:true});
      a.rect(-u,y,u,y+0.76,light);
    }
  } else {
    a.shape([[-w,top+10],[w*0.38,top-5],[w,top-1],[w,top+14],[-w,top+14]],color,
      {to:dark, side:true, name:"crown"});
    a.stroke(-w,top+10,w*0.38,top-5,1.3,edge);
    for (let i=0;i<4;i++) a.rect(w*(0.4+i*0.14),top+1,w*(0.44+i*0.14),top+10,edge);
    a.stroke(w*0.71,top-9,w*0.71,top+1,0.54,dark);
    a.oval(w*0.71,top-9,0.72,0.72,light);
  }
  const roof = top+(setback ? 9 : 10);
  a.rect(-w,roof,w,0,color, { to:dark, grain:3, name:"facade" });
  a.rect(w*0.37,roof,w,0,dark,{to:c.ink,grain:3});
  a.rect(-w,roof,-w+1.1,-3,edge,{to:color});
  a.rect(w*0.35,roof,w*0.35+0.65,-3,edge,{to:color});
  if (setback) {
    for (const u of [-0.79,-0.52,-0.25,0.02,0.58,0.79]) {
      const x = w*u;
      a.rect(x,roof+1,x+1.29,0, u>0.45 ? c.ink : dark);
      for (let y=roof+2;y<-26;y+=4.1) {
        if (r.random() > 0.44) continue;
        a.rect(x,y,x+1.27,y+r.choice([1.7,2.4,3.4]), r.choice([light,edge,color]));
      }
    }
    a.rect(-w*0.28, roof, -w*0.22, -4, edge);
  } else {
    for (let y=roof+2;y<-25;y+=3.2) {
      a.rect(-w+1.2,y,w*0.37,y+1.6,dark);
      if (r.random()<0.65) a.rect(-w+1.2,y,w*r.uniform(-0.3,0.38),y+1.4,edge);
      if (r.random()<0.53) a.rect(w*0.46,y,w-1,y+1,color);
    }
    a.rect(-0.42*w,roof,-0.31*w,0,dark);
  }
}

function river(p, spec, c, horizon, towers) {
  const a = new Part(p,"river",[0,horizon]);
  const r = stream(spec.seed,"light_paths");
  const water = mix(c.middle,c.ink,0.51);
  const depth = 260-horizon;
  a.rect(-3,0,260,depth,mix(c.haze,water,0.43), {to:c.ink, grain:5, name:"depth",
    spots: {pool:[c.x,7,25,31,[29,23,15]]}});
  for (let i=0;i<56;i++) {
    const x=r.uniform(-2,256), y=r.uniform(0,depth);
    const w=r.uniform(0.34,4.3);
    const tint=mix(water,r.choice([c.middle,c.ink,c.cloud,"838ad3"]),r.random());
    const ripples=Array.from({length:11},(_,j)=>[x+r.uniform(-1,1),y*j/10]);
    a.shape([...ripples,...ripples.reverse().map(([u,v])=>[u+w,v])],tint,
      {to:mix(water,c.ink,y/depth), grain:5});
  }
  // Distort the reflection of each real building about the waterfront.
  for (const {x,width,height,color} of towers) {
    const h=Math.min(depth,height*0.69), w=width*0.55;
    const trace=Array.from({length:19},(_,i)=>[r.uniform(-2.1,2.1),i*h/18]);
    a.shape([...trace.map(([u,y])=>[x-w+u,y]),...trace.reverse().map(([u,y])=>[x+w+u,y])],
      mix(color,c.ink,0.33),{to:mix(c.ink,water,0.25),grain:5});
  }
  for (let i=0;i<118;i++) {
    const y=r.uniform(1,depth);
    glint(a,r.uniform(0,256),y,r.uniform(3,20),r.uniform(0.5,2.1),
      mix(c.ink,r.choice([c.middle,water,"a788bb",c.haze]),r.uniform(0.1,0.86)*(1-y/depth*0.65)));
  }
  const lights = [...towers, {x:c.x,width:24,height:96,color:c.disk}];
  for (const {x,width,height,color} of lights) {
    for (let i=0;i<36;i++) {
      const t=(i/36)**1.35, y=t*Math.min(height*0.74,depth);
      const u = x+r.uniform(-1,1)*width*(0.24+t*0.35);
      const bright = mix(color,r.choice([c.disk,"fff9d7",color]),r.random());
      glint(a,u,y,r.uniform(1,7)*(0.62+t),r.uniform(0.38,1.16),
        mix(bright,c.ink,0.02+t*0.50));
    }
  }
}

function promenade(p, spec, c, shore) {
  const r = stream(spec.seed,"promenade");
  const a = new Part(p, "embankment");
  a.rect(-2,shore-3,260,shore,c.ink);
  for (let x=0;x<256;x+=8) {
    const color = r.choice(["ffd27f","ff9670","9bf0eb"]);
    a.rect(x,shore-2.7,x+r.uniform(2,6),shore-2,color);
    glint(a,x+2,shore+r.uniform(1,9),2.8,1.3,mix(color,c.ink,0.38));
  }
  // A nearer suspension bridge crosses the skyline from the moonlit bank.
  const mirror=spec.resolved.side === "left";
  const b = new Part(p,"suspension",[mirror ? 256 : 0,shore],1,mirror);
  const ink="0b142b", edge=c.night ? "ff9476" : "ffc780";
  const deck=x=>12-x*0.075;
  for(const x of [42,151]) {
    const w=x===42 ? 5.4 : 2.9, y=x===42 ? -52 : -24;
    b.rect(x-w,deck(x),x+w,deck(x)+9,ink);
    b.rect(x-w*0.6,y,x+w*0.6,deck(x)+2,ink);
    b.rect(x-w*0.6,y,x-w*0.35,deck(x)+2,edge);
    b.rect(x-w*0.8,y,x+w*0.8,y+2,ink);
    b.oval(x,y-1.3,0.79,0.79,"ff592c");
  }
  const cable = (start,end,startY,endY,sag) => {
    const y = t => (1-t)*startY + t*endY + t*(1-t)*sag;
    const x = t => start + t*(end-start);
    const n = Math.round((end-start)/5);
    for (let i=0;i<n;i++) {
      const s=i/n, t=(i+1)/n;
      b.stroke(x(s),y(s),x(t),y(t),0.95,ink);
      b.stroke(x(s),y(s),x(s),deck(x(s)),0.5,ink);
      b.oval(x(s),y(s),0.56,0.56,c.disk);
    }
  };
  cable(-5,42,-1,-49,45);
  cable(42,151,-49,-22,116);
  cable(151,210,-22,deck(210),21);
  b.stroke(210,deck(210),260,-3,2.8,ink);
  b.stroke(210,deck(210)-2,260,-5,0.7,edge);
  b.stroke(-3,deck(-3),210,deck(210),3.2,ink);
  b.stroke(-3,deck(-3)-2,210,deck(210)-2,0.8,edge);
  for (let x=2;x<198;x+=9) {
    b.oval(x,deck(x)-2.8,0.68,0.68,c.disk);
    if (x<96) glint(b,x,deck(x)+r.uniform(6,24),3.5,1.4,edge);
  }
}

export function city(p, spec, color) {
  const {side,count,title} = spec.resolved;
  const r=stream(spec.seed,"metropolis");
  const shore=r.randint(156,167);
  const right=side==="right";
  const c=atmosphere(p,spec,shore,right ? 51 : 205,r.uniform(title?73:46,85),r.uniform(16,23));
  district(p,spec,c,shore,0);
  district(p,spec,c,shore,1);
  const paint = c.night ? ["32b0ce","cd507a","725bce","e77752"] : ["2c6792","94709c","236c89","b85966"];
  const towers=[];
  for (const [i,u] of [165,206,119,79].slice(0,count).entries()) {
    const x=u+r.uniform(-4,4);
    const top=(title ? 79 : 52)+[0,12,15,28][i]+r.uniform(-4,4);
    towers.push({x:right?x:256-x, width:r.uniform(22,31),
      height:shore-top,color:color??paint[i]});
  }
  towers.forEach((shape,i)=>tower(p,i+1,shape,spec.seed,side,c,shore));
  district(p,spec,c,shore,2);
  river(p,spec,c,shore,towers);
  promenade(p,spec,c,shore);
}
