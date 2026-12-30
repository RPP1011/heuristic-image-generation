"""Two unlabelled, counter-ordered panels. Each group shows four independent draws."""
from round5.synthesize import root,arms,np,json,cv2
from string import ascii_uppercase
def panel(page):
    rng=np.random.default_rng(5711+page)
    keys=json.loads((root/'ranking.json').read_text())
    packs=[]
    for k in arms:
        w=np.load(root/k/'draws.npz');a=w['imgs']
        for candidate in [keys[k][0]]+rng.choice(sorted(keys[k][1:]),3,replace=False).tolist():
            row=np.flatnonzero(w['keys']==candidate)[0]
            packs.append((k,candidate,a[row,page*4:page*4+4]))
    rng.shuffle(packs)
    ans={};img=np.full((8*128,2*530),234,'uint8')
    for n,(k,label,g) in enumerate(packs):
        title=ascii_uppercase[n];ans[title]=[k,int(label)]
        col=n%2*530;r=n//2*128
        cv2.putText(img,title,(col+6,r+72),cv2.FONT_HERSHEY_SIMPLEX,.8,20,2,cv2.LINE_AA)
        for j in range(4):
            c=col+39+j*120
            img[r+6:r+122,c:c+116]=cv2.resize(g[j],(116,116),interpolation=cv2.INTER_CUBIC)
    (root/f'key{page}.json').write_text(json.dumps(ans))
    assert cv2.imwrite(str(root/f'panel{page}.png'),img)
if __name__=='__main__':
    for j in (0,1):panel(j)
