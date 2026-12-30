"""Render two mixed panels from the same frozen learned draws, preserving presentation order within groups."""
from round6.shared import *
from string import ascii_uppercase
def hide(img):
    # Use the same neutral occlusion over each normalized endpoint in all paired groups.
    y,x=np.indices(img.shape);h,w=img.shape
    mask=np.maximum(np.abs(y-(h-1)/2),np.abs(np.abs(x-(w-1)/2)-w/3.68))<17
    return cv2.inpaint(img,mask.astype('uint8'),5,cv2.INPAINT_NS)
def panel(index):
    keys=['relations0','relations1','relations2','relations3','relations4','relations5','recur0','reciprocal0']
    rows=[]
    for k in keys:
        with np.load(R/'models'/(k+'.npz')) as f:
            rows.append((k,f['images'][:4]))
            if k in ('relations0','recur0','reciprocal0'):rows.append((k+'-control',f['random'][:4]))
    np.random.default_rng(701+index).shuffle(rows)
    pic=np.full((120*len(rows),776),230,'uint8')
    key={}
    for j,(label,a) in enumerate(rows):
        key[ascii_uppercase[j]]=label
        cv2.putText(pic,ascii_uppercase[j],(8,120*j+64),cv2.FONT_HERSHEY_SIMPLEX,.83,30,2,cv2.LINE_AA)
        for b,g in enumerate(a):
            pic[4+120*j:116+120*j,44+182*b:220+182*b]=hide(g) if index else g
    (R/f'key{index}.json').write_text(json.dumps(key,indent=1))
    cv2.imwrite(str(R/f'panel{index}.png'),pic)
if __name__=='__main__':
    panel(0);panel(1)
