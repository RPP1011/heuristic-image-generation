// Offline counterparts of codec.encode and branches.tree.group(mode="color").
// Inputs are interleaved RGB bytes and the frozen 256 by 16 brightness book.
function encodePhoto(rgb, book) {
  if (rgb.length !== 128 * 128 * 3 || book.length !== 256 ||
      book.some(row => row.length !== 16)) {
    throw new Error("Expected 128 × 128 RGB and a 256 × 16 pattern dictionary");
  }
  const f = Math.fround;
  const levels = [0, 1, 2, 3, 5, 7, 10, 14, 19, 25, 32, 42, 54, 69, 88, 113];
  const luminance = new Float32Array(16);
  const sums = new Float32Array(8);
  const grid = [];
  function color(total) {
    // NumPy rounds exact half steps to the nearest even code.
    const scaled = f(f(total / 16) * f(31 / 255));
    const q = Math.floor(scaled);
    return scaled - q === 0.5 ? q + (q & 1) : Math.round(scaled);
  }
  for (let y = 0; y < 128; y += 4) {
    for (let x = 0; x < 128; x += 4) {
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < 16; k++) {
        const i = 3 * ((y + (k >> 2)) * 128 + x + (k & 3));
        r += rgb[i];
        g += rgb[i + 1];
        b += rgb[i + 2];
        luminance[k] = (rgb[i] + rgb[i + 1] + rgb[i + 2]) / 3;
      }
      // Float32 pairwise reduction as used by the 16-element NumPy mean.
      for (let k = 0; k < 8; k++) sums[k] = luminance[k] + luminance[k + 8];
      const left = f(f(sums[0] + sums[1]) + f(sums[2] + sums[3]));
      const right = f(f(sums[4] + sums[5]) + f(sums[6] + sums[7]));
      const mean = f(left + right) / 16;
      for (let k = 0; k < 16; k++) luminance[k] -= mean;
      let best = -Infinity, id = 0;
      for (let j = 0; j < 256; j++) {
        let dot = 0;
        const row = book[j];
        for (let k = 0; k < 16; k++) dot = f(dot + row[k] * luminance[k]);
        if (dot > best) {
          best = dot;
          id = j;
        }
      }
      let gain = 0;
      while (gain < 15 && best / 16 >= (levels[gain] + levels[gain + 1]) / 2) gain++;
      grid.push([color(r), color(g), color(b), id, gain]);
    }
  }
  return grid;
}

// edgeCosts = -np.log1p(-np.load("run/branch_affinity.npz")["color"]).
// Node 1024 + i is the parent of children[i]. Leaves are in raster order.
function tokenTree(grid, edgeCosts) {
  if (grid.length !== 1024 || edgeCosts.length !== 10 ||
      edgeCosts.some(c => !Number.isFinite(c) || c < 0)) {
    throw new Error("Expected 1024 cells and ten nonnegative boundary costs");
  }
  const edges = [0.5, 1, 1.5, 2.3, 3.5, 5, 7, 10, 15];
  const adj = Array.from({length: 1024}, () => new Map());
  const areas = Array(1024).fill(1);
  const heap = [], children = [];

  function before(a, b) {
    for (let j = 0; j < 4; j++) {
      if (a[j] !== b[j]) return a[j] < b[j];
    }
    return false;
  }
  function push(a, b, total, length) {
    const m = areas[a], n = areas[b];
    const cost = (total / length + 0.01) * Math.sqrt(m * n / (m + n));
    const item = [cost, m + n, a, b];
    let i = heap.length;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!before(item, heap[p])) break;
      heap[i] = heap[p];
      i = p;
    }
    heap[i] = item;
  }
  function pop() {
    if (!heap.length) throw new Error("Disconnected grid");
    const front = heap[0], tail = heap.pop();
    if (heap.length) {
      let i = 0;
      while (2 * i + 1 < heap.length) {
        let k = 2 * i + 1;
        if (k + 1 < heap.length && before(heap[k + 1], heap[k])) k++;
        if (!before(heap[k], tail)) break;
        heap[i] = heap[k];
        i = k;
      }
      heap[i] = tail;
    }
    return front;
  }
  function join(a, b) {
    const p = grid[a], q = grid[b];
    const rms = Math.sqrt(((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 +
                           (p[2] - q[2]) ** 2) / 3);
    let bin = 0;
    while (bin < edges.length && rms > edges[bin]) bin++;
    const pair = [edgeCosts[bin], 1];
    adj[a].set(b, pair);
    adj[b].set(a, pair);
    push(a, b, ...pair);
  }
  for (let i = 0; i < 1024; i++) if (i % 32 !== 31) join(i, i + 1);
  for (let i = 0; i < 992; i++) join(i, i + 32);

  while (children.length < 1023) {
    const [, size, a, b] = pop();
    if (!adj[a] || !adj[b]) continue;
    const parent = areas.length;
    children.push([a, b]);
    areas.push(size);
    const merged = adj[a];
    merged.delete(b);
    adj[b].delete(a);
    for (const [k, [value, length]] of adj[b]) {
      adj[k].delete(b);
      const [old, count] = merged.get(k) || [0, 0];
      merged.set(k, [old + value, count + length]);
    }
    adj[a] = adj[b] = null;
    adj.push(merged);
    for (const [k, pair] of merged) {
      adj[k].delete(a);
      adj[k].set(parent, pair);
      push(k, parent, ...pair);
    }
  }
  return children;
}

// Pattern types 0..255 are global. Repeated subtrees share local composite IDs.
function conceptTypes(grid, children) {
  const types = grid.map(c => c[3]), origins = grid.map((c,i) => i);
  const pool = new Map(), roles = [], definitions = {};
  for (const k of types) definitions[k]={id:k,children:[],pattern:k};
  for (let [a,b] of children) {
    if (origins[b]<origins[a]) [a,b]=[b,a];
    const delta=[origins[b]%32-origins[a]%32,(origins[b]>>5)-(origins[a]>>5)];
    const signature=[types[a],types[b],...delta].join(",");
    if (!pool.has(signature)) pool.set(signature,256+pool.size);
    const k=pool.get(signature);
    definitions[k]={id:k,children:[{type:types[a],role:0},{type:types[b],role:1}],delta};
    roles.push([a,b]); types.push(k); origins.push(origins[a]);
  }
  const paths=[], occurrences={};
  paths[2046]=[];
  for(let i=2046;i>=0;i--){
    (occurrences[types[i]]??=[]).push(i);
    if(i>=1024) roles[i-1024].forEach((child,j)=>{paths[child]=paths[i].concat(j)});
  }
  return {types,roles,definitions,occurrences,paths};
}
