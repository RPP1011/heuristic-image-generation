"""Strip anchor RGB from the editable shape dictionary."""
import base64,json
from pathlib import Path
import cv2
import numpy as np

def main():
    bank=json.loads(Path('shapes.json').read_text())
    for views in bank.values():
        for v in views:
            img=cv2.imdecode(np.frombuffer(base64.b64decode(v.pop('texture')),dtype=np.uint8),-1)
            img[:,:,:3]=0
            v['alpha']=base64.b64encode(cv2.imencode('.png',img,[cv2.IMWRITE_PNG_COMPRESSION,9])[1]).decode()
    Path('outlines.json').write_text(json.dumps(bank,separators=(',',':'))+'\n')
if __name__=='__main__':main()
