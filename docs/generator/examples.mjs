// Optional planner fitted by latent_programs/dream_transfer. No scene vocabulary
// here. The learned bank is fixed to one seed and loaded explicitly by callers.
import { plan as nativePlan, build as nativeBuild } from "./index.mjs";

const words = text => text.toLowerCase().match(/[a-z]+/g) ?? [];
const field = (obj, key) => Object.hasOwn(obj, key) ? obj[key] : undefined;
const path = (model, word, role) => word === role ? 0
  : field(field(model.lexicon, word) ?? {}, role) ?? Infinity;

function bindings(model, tokens, groups) {
  // Find a named part near each palette word. A WordNet path is an
  // approximation, so keep its length in the plan and score exact names first.
  const links = [];
  for (let i = 0; i < tokens.length; i++) {
    const color = tokens[i];
    if (!field(model.maps, color)) continue;
    let best;
    for (let j = i+1; j < Math.min(i+4, tokens.length); j++) {
      const word = tokens[j];
      if (field(model.maps, word) || word === "|") break;
      for (const group of groups) for (const role of words(group)) {
        const distance = path(model, word, role);
        if (Number.isFinite(distance) && (!best || best.distance > distance))
          best = {color, word, group, distance};
      }
    }
    if (best) links.push(best);
  }
  return links;
}

function choose(model, prompt, material) {
  const quote = /["“‘']([^"”’']+)["”’']/;
  const literal = prompt.match(quote)?.[1];
  const tokens = prompt.replace(quote, " ").toLowerCase().match(/[a-z]+|[,.;:]/g)
    ?.map(w => /^[a-z]/.test(w) ? w : "|") ?? [];
  const candidates = [];
  for (const row of model.records) {
    const anchors = tokens.filter(word => row.anchors.some(head => path(model, word, head) === 0));
    if (!anchors.length) continue;
    for (const {controls, groups, program} of row.variants) {
      const edits = material ? bindings(model, tokens, groups) : [];
      const used = new Set(anchors);
      const active = {};
      let score = anchors.length;
      for (const [slot, feature] of Object.entries(row.effects)) {
        const present = controls[slot] !== feature.absent;
        const found = feature.quoted ? Boolean(literal) : feature.cues.every(w => tokens.includes(w));
        if (found !== present) score--;
        if (found && present) {
          score++;
          active[slot] = feature.quoted ? literal : controls[slot];
          for (const word of feature.cues) used.add(word);
        }
      }
      for (const {color, word, distance} of edits) {
        used.add(word);
        used.add(color);
        score += 1/(1+distance);
      }
      const defaults = Object.fromEntries(Object.entries(controls).filter(([k])=>!Object.hasOwn(active,k)));
      candidates.push({
        program, example:row.number, score, anchors, edits, explicit:active, defaults,
        resolved:{...controls, ...active},
        unparsed:tokens.filter(w => w !== "|" && !used.has(w)),
      });
    }
  }
  // Stable ties use the original training order. No random retries.
  return candidates.sort((a,b) => b.score-a.score)[0];
}

function expand(model, bank, spec) {
  const template = bank.programs[spec.program];
  const row = model.records.find(r => r.number === spec.example);
  const result = {units:template.units, groups:structuredClone(template.groups), surfaces:{}};
  let depth = 0;
  for (const [name,[id,seed]] of Object.entries(template.refs)) {
    const surf = structuredClone(bank.parts[id]);
    surf.depth = ++depth;
    if (surf.grain) surf.grain.push(seed);
    if (surf.text) {
      for (const [key, f] of Object.entries(row.effects)) {
        if (f.quoted && row.observed[key] === surf.text.value)
          surf.text.value = spec.resolved[key];
      }
    }
    const target = spec.edits.find(edit => edit.group === surf.parent);
    if (target) {
      const map = model.maps[target.color];
      const rgb = [...surf.tone.base, 1];
      surf.tone.base = [0,1,2].map(c => Math.max(0, Math.min(255,
        Math.round(rgb.reduce((sum,x,i) => sum+x*map[i][c],0)))));
    }
    result.surfaces[name] = surf;
  }
  return result;
}

export function withExamples(model, bank) {
  return {
    plan(prompt, seed = model.seed, {material = true} = {}) {
      const match = choose(model, prompt, material);
      if (!match) return nativePlan(prompt, seed);
      if (seed !== model.seed) throw Error("Example bank requires seed " + model.seed);
      return {prompt, seed, source:"examples", ...match};
    },
    build(spec) {
      return spec.source === "examples" ? expand(model, bank, spec) : nativeBuild(spec);
    },
  };
}
