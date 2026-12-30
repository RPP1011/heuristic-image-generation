// Offline smoke test of the embedded script and its controls, using a minimal DOM.
const fs = require('node:fs'), assert = require('node:assert/strict'), vm = require('node:vm');
class Element {
  constructor() { this.children = [] }
  append(...items) { this.children.push(...items) }
  replaceChildren(...items) { this.children = items }
  setAttribute(key, val) { this[key] = val }
  get lastChild() { return this.children.at(-1) }
}
const elements = {};
const document = {
  getElementById: key => elements[key] ??= new Element(),
  createElement: () => new Element(),
};
document.getElementById('mode').value = 'detail';
const html = fs.readFileSync('pet_gallery.html', 'utf8');
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0], {document, Image: Element});
const e = elements;
assert.equal(e.blind.children.length, 16);
for (const species of ['cat', 'dog']) {
  e[species].onclick();
  for (const mode of ['shoe','seam','single','center','mask','map','detail']) {
    e.mode.value = mode;
    e.mode.onchange();
    assert.equal(e.gallery.children.length, 12);
    for (const b of e.gallery.children) {
      b.onclick();
      assert.ok(b['aria-pressed']);
      assert.match(b.lastChild.src, /^data:image\/png;base64,iVBOR/);
      assert.ok(e.title.textContent.toLowerCase().startsWith(species));
      assert.equal(e.compare.children.length, 4);
      assert.ok(e.program.textContent.length > 5);
    }
  }
}
console.log('All 168 selections passed.');
