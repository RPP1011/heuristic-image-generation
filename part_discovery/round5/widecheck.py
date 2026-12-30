"""Randomized display of the twelve wider modes."""
from round5.synthesize import *
from string import ascii_uppercase
def make():
    groups=[]
    for k in arms:
        w=np.load(root/k/'wide.npz')
        for j in range(3):groups.append((k,j,w['draws'][j,:4]))
    np.random.default_rng(8105).shuffle(groups)
    result={};pic=np.full((6*128,2*526),240,'uint8')
    for n,(k,j,g) in enumerate(groups):
        t=ascii_uppercase[n];result[t]=[k,j]
        c=n%2*526;y=n//2*128
        cv2.putText(pic,t,(c+5,y+74),cv2.FONT_HERSHEY_SIMPLEX,.8,20,2,cv2.LINE_AA)
        for h,v in enumerate(g):
            x=c+36+h*120;pic[y+6:y+122,x:x+116]=cv2.resize(v,(116,116),interpolation=cv2.INTER_CUBIC)
    (root/'key2.json').write_text(json.dumps(result))
    assert cv2.imwrite(str(root/'panel2.png'),pic)
if __name__=='__main__':make()
