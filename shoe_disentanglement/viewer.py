import json,base64,numpy as np
from pathlib import Path
def unpack(path):
    with np.load(path) as z:
        def blob(k):
            a=z[k].astype("i1" if k=="axes" else "<f4")
            return base64.b64encode(a.tobytes()).decode()
        return {k:blob(k) for k in z.files}
def build(folder=Path("run")):
    state=json.loads((folder/"history.json").read_text())
    data=dict(bank=unpack(folder/"bank.npz"),models=[unpack(folder/state["active"][str(c)]) for c in range(6)])
    Path("shoe_lab.html").write_text(Path("template.html").read_text().replace("__WEIGHTS__",json.dumps(data)))
if __name__=="__main__": build()
