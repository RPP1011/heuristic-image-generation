from pathlib import Path
import json
def build():
    def read(name):return json.loads(Path(name+'.json').read_text())
    data={k:read(k) for k in ['model','examples','motion','shapes']}
    js='const data='+json.dumps(data,separators=(',',':'))+';\n'+Path('pen.js').read_text()
    page=Path('page.html').read_text().replace('__PEN__',js)
    Path('shape_programs.html').write_text(page)
if __name__=='__main__':build()
