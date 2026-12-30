import base64,json,numpy as np
from pathlib import Path
images=['data:image/png;base64,'+base64.b64encode(Path(f'grid{i}.png').read_bytes()).decode() for i in range(2)]
s=Path('walkthrough.html').read_text().replace('LIST_HERE',json.dumps(np.load('generation.npz')['prompts'].tolist())).replace('IMAGES_HERE',json.dumps(images))
Path('coco_attention.html').write_text(s)
