// Run from latent_programs with node partstudy/preview.mjs.
// Only the inferred parts determine geometry. A noun is used as a label.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFileSync } from "node:fs";
import { Part, scene } from "../../docs/generator/draw.mjs";
import { render, visibility } from "../../docs/renderer.mjs";

const { words, programs } = JSON.parse(readFileSync("run/partstudy/library.json", "utf8"));
assert.equal(words.length, 80);
assert.equal(new Set(words).size, words.length);

const size = 144, scale = 256 / 48, step = 5;
const background = "f2f4f2", orange = "e27b36";
const palette = ["224767", "268c87", "6f9fc2", "745a93", "458084", "48619a", "7dac9e"];

function expand(parts) {
  const p = scene();
  new Part(p, "ground").rect(-1, -1, 257, 257, background);
  const subject = new Part(p, "subject", [128, 128]);
  for (const [i, values] of parts.entries()) {
    assert.ok(values.length === 5 && values.every(Number.isFinite));
    const [x, y, rx, ry, clockwise] = values;
    assert.ok(rx > 0 && ry > 0);
    const part = new Part(p, "part_" + (i+1), [scale*x, scale*y], scale, false, subject.name);
    p.groups[part.name].turn_deg = -clockwise;
    // Reserve orange for the edited part, even in a long list of ellipses.
    part.oval(0, 0, rx, ry, i === 1 ? orange : palette[(i > 1 ? i-1 : i) % palette.length]);
  }
  return p;
}

function changedPixels(a, b, oldIds, newIds, target) {
  // Each output pixel averages four samples. No other sample can change
  // ownership, and pixels outside both visible footprints must agree.
  const affected = new Uint8Array(size * size);
  for (let i = 0; i < oldIds.length; i++) {
    if (oldIds[i] === newIds[i]) continue;
    assert.ok(oldIds[i] === target || newIds[i] === target);
    const pixel = Math.floor(i / (4*size))*size + Math.floor((i % (2*size)) / 2);
    affected[pixel] = 1;
  }
  let count = 0;
  for (let i = 0; i < a.length; i += 4) {
    if (a[i] === b[i] && a[i+1] === b[i+1] && a[i+2] === b[i+2]) continue;
    assert.ok(affected[i/4], "Pixel changed outside the moved part");
    count++;
  }
  return count;
}

const originals = [], edits = [], results = [];
for (const word of words) {
  const parts = programs[word].parts;
  const p = expand(parts);
  const before = await render(p, size);
  const oldIds = visibility(p, size).ids;
  // IDs are assigned in ascending depth, starting at one for the ground.
  function hiddenParts(ids) {
    const present = new Set(ids);
    return parts.flatMap((_,i) => present.has(i+2) ? [] : [i+1]);
  }
  const hidden = hiddenParts(oldIds);
  let hiddenAfter = [];
  let after = before, changed = null;
  if (p.groups.part_2) {
    p.groups.part_2.shift = [step*scale, 0];
    after = await render(p, size);
    const newIds = visibility(p, size).ids;
    hiddenAfter = hiddenParts(newIds);
    changed = changedPixels(before.bytes, after.bytes, oldIds, newIds, 3);
  }
  results.push({word, parts:parts.length, hidden, hiddenAfter, changed});
  originals.push(Buffer.from(before.bytes));
  if (edits.length < 6) edits.push(Buffer.from(after.bytes));
}

// Pillow only lays out the existing RGBA renders and labels. Send the
// pixels over stdin to avoid writing temporary images or source photos.
const layout = String.raw`
import json
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

stream = sys.stdin.buffer
size, rows, step = json.loads(stream.readline())
out = Path("run/partstudy")
ink = "#142e44"
def font(n, bold=False):
    face = "Bold" if bold else "Regular"
    return ImageFont.truetype("../docs/fonts/OpenSans-" + face + ".ttf", n)

def image():
    data = stream.read(4 * size * size)
    return Image.frombytes("RGBA", (size, size), data).convert("RGB")

def label(pen, x, y, word):
    name = word.replace("_", " ")
    for pt in range(16, 9, -1):
        face = font(pt)
        if pen.textlength(name, font=face) <= size:
            break
    pen.text((x + size/2, y), name, anchor="mt", fill=ink, font=face)

originals = [image() for row in rows]
edits = [image() for i in range(6)]
margin, gap, caption = 24, 12, 36
width = 2*margin + 8*size + 7*gap
height = 2*margin + 2*44 + 10*(size+caption)
gallery = Image.new("RGB", (width, height), "white")
pen = ImageDraw.Draw(gallery)
y = margin
for start, stop, title in [(0, 64, "64 original subjects"), (64, 80, "16 new subjects")]:
    pen.text((margin, y), title, font=font(23, True), fill=ink, anchor="lt")
    y += 44
    for i in range(start, stop):
        x = margin + (i%8)*(size+gap)
        gallery.paste(originals[i], (x, y))
        label(pen, x, y+size+7, rows[i]["word"])
        if i%8 == 7:
            y += size+caption
gallery.save(out / "gallery.png")

left = margin + 90
width = left + 6*size + 5*gap + margin
comparison = Image.new("RGB", (width, 142+2*size), "white")
pen = ImageDraw.Draw(comparison)
pen.text((margin, margin), f"Move the orange part {step} units right", anchor="lt",
         fill=ink, font=font(23, True))
for i in range(6):
    x = left + i*(size+gap)
    label(pen, x, 68, rows[i]["word"])
    for j, (title, view) in enumerate([("Before", originals[i]), ("After", edits[i])]):
        y = 94+j*(size+gap)
        if i == 0:
            pen.text((margin, y+size/2), title, font=font(17, True), anchor="lm", fill=ink)
        comparison.paste(view, (x,y))
    if not rows[i]["changed"]:
        note = "No second part" if rows[i]["changed"] is None else "No visible change"
        pen.text((x+size/2, y+size+5), note, anchor="mt", fill=ink, font=font(12))
comparison.save(out / "edits.png")
`;
const metadata = Buffer.from(JSON.stringify([size,results,step]) + "\n");
const sheets = spawn("python3", ["-c", layout], {stdio:["pipe","inherit","inherit"]});
const complete = once(sheets, "close");
sheets.stdin.end(Buffer.concat([metadata,...originals,...edits]));
const [status] = await complete;
assert.equal(status, 0);
console.log(JSON.stringify({
  subjects: results.length,
  parts: results.reduce((sum,r) => sum+r.parts,0),
  tested: results.filter(r => r.changed !== null).length,
  effective: results.filter(r => r.changed > 0).length,
  hidden: results.filter(r => r.hidden.length).map(r => [r.word,r.hidden]),
  hiddenAfter: results.filter(r => r.hiddenAfter.length).map(r => [r.word,r.hiddenAfter]),
  unchanged: results.filter(r => r.changed === 0).map(r => r.word),
  noSecondPart: results.filter(r => r.changed === null).map(r => r.word),
  firstSix: results.slice(0,6),
},null,2));
