// Take a wide viewport from the original JS renderer, leaving scene units square.
import fs from 'node:fs';
import {render} from '../../docs/renderer.mjs';
const [file, w, h] = process.argv.slice(2);
const size=Number(w), height=Number(h);
const {bytes}=await render(JSON.parse(fs.readFileSync(file)),size);
const y=Math.floor((size-height)/2);
process.stdout.write(bytes.subarray(y*size*4,(y+height)*size*4));
