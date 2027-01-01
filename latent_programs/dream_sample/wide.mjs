// The on-device field with a wide viewport. Preserve the full square separately.
import fs from 'node:fs';
import {render} from '../../docs/renderer.mjs';
const dir = process.argv[2], size = 2048;
const p = JSON.parse(fs.readFileSync(dir+'/scene.json'));
const {bytes} = await render(p,size);
const top = 50*size/256, height = size/2;
process.stdout.write(bytes.subarray(4*size*top,4*size*(top+height)));
