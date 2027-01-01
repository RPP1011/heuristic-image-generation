import { stream } from "./random.mjs";

// A noun selects a family and a role within it. Quantities and colours are
// attached to that role, never to a word inside a title.
const nouns = {
  alpine: { train: "(?:steam )?(?:train|locomotive)s?", count: "(?:carriages?|coaches|coach|train cars?)", setting: "alpine|alps|mountains?|viaduct|railway" },
  reef: { count: "(?:tropical )?(?:fish(?:es)?|clownfish|tangs?)", setting: "underwater|(?:coral )?reefs?|corals?" },
  city: { count: "(?:skyscrapers?|towers?)", setting: "city|skyline|cityscape" },
  desert: { count: "(?:hot[ -]air )?balloons?", setting: "desert|mesas?|saguaros?|cacti|cactus" },
  table: { vase: "vases?", flowers: "flowers?|daisies|daisy", mugs: "(?:coffee )?(?:cups?|mugs?)|coffee", apples: "apples?", setting: "still life|tabletop" },
  space: { rocket: "rocket(?: ship)?s?|spaceships?", planet: "(?:ringed )?planets?|saturn", count: "moons?", setting: "(?:outer )?space|cosmos" },
};
const profiles = {
  alpine: ["day",3,5,"carriages","Place the locomotive on the requested side. Hitch each carriage along the bridge."],
  reef: ["day",3,8,"fish","Place the biggest fish on the requested side and distribute the rest between the corals."],
  desert: ["sunset",3,4,"balloons","Scale the balloons by distance above the mesas."],
  city: ["night",2,4,"towers","Align the towers with their reflections. Count only the landmark towers."],
  table: ["dawn",0,0,"","Rest the vase and cups on the table, then arrange apples in front."],
  space: ["night",2,3,"moons","Keep the rocket on the requested side and leave space for its exhaust."],
};
const skip = new Set(("a an the and of at in on by over with for to above below near through among against across next beside " +
  "retro travel vintage poster print art scene sky stars starry flying steaming tall high snowy snow peaks " +
  "arch stone bridge crossing valley water river reflected reflections wooden table saucer").split(" "));

export function setting(s, facts, seed, prompt, numbers, colors) {
  const amounts = {...numbers,six:6,seven:7,eight:8,nine:9,ten:10};
  const entries = Object.entries(nouns).flatMap(([kind,words])=>
    Object.entries(words).map(([key,pattern])=>({kind,key,pattern})));
  const terms = entries.map(e=>"("+e.pattern+")").join("|");
  const re = new RegExp("\\b(?:("+Object.keys(amounts).join("|")+"|\\d+)\\s+)?"+
    "(?:striped\\s+)?(?:("+Object.keys(colors).join("|")+")(?:[ -]striped)?\\s+)?(?:"+terms+")\\b","g");
  const phrases = [];
  let rest = s.replace(re,(match,amount,color,...captures)=>{
    const index = captures.findIndex(Boolean);
    const {kind,key} = entries[index];
    const word = captures[index];
    const plural = word.endsWith("s") || word==="fish" || word==="clownfish" || word==="coffee";
    const n = amount ? amounts[amount] ?? Number(amount) : plural?undefined:1;
    phrases.push({kind,key,n,color,word});
    if (/\bstriped\b/.test(match)) {
      const role = kind==="reef" && key==="count" ? "fish"
        : ({mugs:"mug",apples:"apple",vase:"vase",rocket:"rocket"})[key];
      if (role) facts[role+"_striped"] = true;
      else return " striped ";
    }
    return " ";
  });
  if (!phrases.length) return null;
  // "moon" can simply describe the sky of a terrestrial landscape.
  if (phrases.some(t=>t.kind!=="space") && phrases.some(t=>t.word==="moon"&&t.n===1)) {
    rest += " moon";
    phrases.splice(phrases.findIndex(t=>t.word==="moon"&&t.n===1),1);
  }
  const kind = phrases[0].kind;
  if (phrases.some(t=>t.kind!==kind) || /\b(?:lighthouses?|cottages?|sailboats?)\b/.test(s))
    throw Error("Choose one setting per poster. See the prompt guide for supported combinations.");
  const [time,usual,max,unit,layout] = profiles[kind];
  facts.kind = kind;
  const defaults = {title:"",time,side:stream(seed,"placement").choice(["left","right"])};
  if (max) Object.assign(defaults,{count:usual,color:null});
  const sides = new Set();
  rest = rest.replace(/\b(?:(?:on|to|at)\s+)?(?:the\s+)?(left|right)\b/g,(_,side)=>{
    sides.add(side);
    return " ";
  });
  if (sides.size>1) throw Error("Give one side for the main subject");
  if (sides.size) facts.side = [...sides][0];

  const seen = new Set();
  for (const {key,n,color,word} of phrases) {
    if (key==="setting") {
      if (color) rest+=" "+color;
      continue;
    }
    if (seen.has(key)) throw Error("Use one phrase for "+word);
    seen.add(key);
    if (key==="count") {
      const min = kind==="space" ? 0 : 1;
      if (n!=null && (n<min || n>max)) throw Error("Choose "+min+" to "+max+" "+unit);
      if (n!=null) facts.count=n;
      if (color) facts[kind==="space"?"moon_color":"color"]=color;
    } else if (["mugs","apples","flowers"].includes(key)) {
      const limit = {flowers:7,mugs:2,apples:3}[key];
      if (n>limit) throw Error("Maximum "+limit+" "+key);
      facts[key] = n ?? (word==="coffee"?1:key==="flowers"?5:2);
      if (color) facts[key.slice(0,-1)+"_color"]=color;
    } else {
      if (n!==1) throw Error("One "+key+" is supported");
      if (key!=="train") facts[key]=true;
      if (color) facts[{train:"color",rocket:"color",planet:"planet_color",vase:"vase_color"}[key]]=color;
    }
  }
  if (kind==="table") {
    const full = !seen.size;
    Object.assign(defaults,{vase:full || !!facts.flowers,flowers:full?5:0,mugs:full?1:0,apples:full?2:0,
      flower_color:"white",apple_color:"red",mug_color:"teal",vase_color:"blue"});
  }
  if (kind==="space") {
    Object.assign(defaults,{rocket:!seen.has("planet"),planet:true,color:"red",planet_color:"orange",moon_color:"teal"});
  }
  for (const key of Object.keys(facts)) delete defaults[key];
  const unparsed = (rest.match(/[\p{L}\p{N}_-]+/gu)||[]).filter(w=>!skip.has(w));
  return { prompt,seed,explicit:facts,defaults,resolved:{...defaults,...facts},unparsed,rules:{layout} };
}
