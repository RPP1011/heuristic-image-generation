"""Exercise the same JS as the viewer against exported PyTorch fixtures."""
import json,subprocess
from build import root,build,unpack
build()
source=(root/'factor_lab.html').read_text().split('<script>')[1].split('</script>')[0]
tests=(root/'test.js').read_text()
fixture=json.dumps(unpack(root/'model/parity.npz'))
stub=(root/'dom_stub.js').read_text()
subprocess.run(['node'],input=(stub+'\n'+source+'\nconst fixtures='+fixture+';\n'+tests).encode(),check=True)
