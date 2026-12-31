// python3 -m promptcraft.fit dev | node promptcraft/evaluate.mjs
import { readFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { rank, lookup } from "../../docs/prompts.mjs";

const memory = JSON.parse(readFileSync(new URL("../../docs/prompt-memory.json",import.meta.url)));
const predictions = new Map(), seen = new Set(), totals = new Map();
let queries = 0, coverage = 0, broad = 0;
for await (const line of createInterface({input:process.stdin})) {
  const [image,word,gold] = JSON.parse(line);
  seen.add(image);
  if (!predictions.has(word)) {
    const {head, source} = lookup(word,memory);
    const top = rank(head,memory);
    const pairs = rows => rows.slice(0,3).map(r => [r.relation,r.object]);
    predictions.set(word, {source, models:{
      popular:memory.popular, counts:pairs([...top].sort((a,b)=>b.count-a.count ||
        (a.relation < b.relation ? -1 : a.relation > b.relation ? 1 : a.object < b.object ? -1 : 1))),
      ranked:pairs(top),
    }});
  }
  const {models,source} = predictions.get(word);
  queries++;
  if (models.ranked.length) coverage++;
  if (source === "WordNet") broad++;
  for (const [model,guesses] of Object.entries(models)) {
    for (const k of [1,3]) {
      const tag = model + k;
      if (!totals.has(tag)) totals.set(tag,new Map());
      const byWord = totals.get(tag);
      const score = byWord.get(word) ?? {hits:0,n:0};
      score.n++;
      if (guesses.slice(0,k).some(([r,t]) => gold.some(([p,u]) => r===p && t===u))) score.hits++;
      byWord.set(word,score);
    }
  }
}
const stats = {};
for (const [key,byWord] of totals) {
  const rows = [...byWord.values()];
  const hits = rows.reduce((s,x)=>s+x.hits,0);
  stats[key] = {hits, rate:hits/queries, macro:rows.reduce((s,x)=>s+x.hits/x.n,0)/rows.length};
}
console.log(JSON.stringify({images:seen.size, queries, types:predictions.size, coverage, broad, stats},null,2));
