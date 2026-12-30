"""Check browser rasterization against the union of the projected training cuboids."""
import base64,json,shutil
from pathlib import Path
from playwright.sync_api import sync_playwright
import cv2
import numpy as np
from learn import project,parts

JS="""async ([group,slot])=>{
  const plan={objects:[{box:[0,0,1,1],key:17,ids:[]}],
    furniture:{choices:[{object:0,group,slot,tint:[152,90,67]}]}};
  const result=await test.draw(plan);
  return result.canvas.toDataURL().split(',')[1]
}"""
def main():
    db=json.loads(Path('furniture.json').read_text())
    results={}
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=browser.new_page(offline=True)
        page.add_script_tag(content="function supportModel(db){return {draw:p=>db.furnitureLayer(p,0,x=>x)}}")
        page.add_script_tag(path="furniture.js")
        page.evaluate("bank=>{window.test=furnitureModel({furniture:bank})}",db)
        for group,rows in db.items():
            scores=[]
            for slot,row in enumerate(rows):
                q=row['parameters']
                assert parts(q)==row['blocks']
                expected=np.zeros((768,768),np.uint8)
                for box in np.rint(768*(.08+.84*project(q))-.5).astype('i'):
                    cv2.fillConvexPoly(expected,cv2.convexHull(box),1)
                buf=base64.b64decode(page.evaluate(JS,[group,slot]))
                got=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_UNCHANGED)[:,:,3]>=128
                scores.append(float((expected&got).sum()/(expected|got).sum()))
            results[group]=scores
        browser.close()
    print('Count, min, mean',np.size(list(results.values())),np.min(list(results.values())),np.mean(list(results.values())))
    assert np.min(list(results.values()))>.98
    Path('raster.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
