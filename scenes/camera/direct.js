// Optional, hand-written framing instructions. No prompt IDs or category labels.
function directedModel(model){
  function instructions(text){
    const t=text.toLowerCase().replace(/[-_]/g,' ');
    let x=null,y=null,span=null;
    const side=t.match(/\b(left|right)(?: hand)? (?:edge|half|side|third|corner)\b|\b(?:frame|image|photo|picture) (left|right)\b/);
    if(side)x=(side[1]||side[2])==='left'?.25:.75;
    if(/\b(centred|centered|in the cent(?:er|re) of the (?:frame|photo|image))\b/.test(t))x=.5;
    if(/\b(?:top|upper) (?:edge|half|third|corner)\b/.test(t))y=.25;
    if(/\b(?:bottom|lower) (?:edge|half|third|corner)\b/.test(t))y=.75;
    if(/\b(close ?up|fills? the frame|filling the frame|tight shot|tightly cropped)\b/.test(t))span=.875;
    else if(/\b(wide (?:view|shot|angle)|long shot|in the distance|distant view|far away)\b/.test(t))span=.29;
    return {x,y,span};
  }
  function run(text,seed,mode='camera',edit={}){
    if(mode!=='directed')return model.run(text,seed,mode,edit);
    const p=model.run(text,seed,'camera',edit);
    if(!p.camera.want)return p;
    const [s,x,y]=p.camera.want;
    const d=instructions(text);
    const zoom=(edit.zoom??1)*(d.span??s)/s;
    const pan=[(edit.pan?.[0]??0)+(d.x??x)-x,(edit.pan?.[1]??0)+(d.y??y)-y];
    const q=model.run(text,seed,'camera',{...edit,zoom,pan});
    q.camera.mode=mode;q.camera.instructions=d;
    return q;
  }
  return {...model,run,instructions};
}
