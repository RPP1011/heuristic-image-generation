const fs=require("fs");
let base=fs.readFileSync('check.cjs','utf8').split('new Function')[0].replace("const fs=require('fs'),assert=require('assert');","")
new Function('fs',base+"\n new Function('fs',src+';'+fs.readFileSync('examples.js','utf8'))(fs)")(fs)
