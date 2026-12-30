"""Secondary blind check using a uniform upper strip and later samples. No mask cues."""
from round6.shared import *
from string import ascii_uppercase
def main():
    labels=['relations0','reciprocal0','recur0','consensus0','appearance0','relations2','relations3','relations4','relations5','relations1']
    labels.extend([k+'-control' for k in labels[:5]])
    np.random.default_rng(76215).shuffle(labels)
    key=dict(zip(ascii_uppercase,labels))
    out=np.full((len(labels)*64,776),230,'uint8')
    for j,(letter,k) in enumerate(key.items()):
        a=np.load(R/'models'/(k.split('-')[0]+'.npz'))['random' if '-' in k else 'images'][4:8,:39]
        cv2.putText(out,letter,(8,j*64+39),cv2.FONT_HERSHEY_SIMPLEX,.7,30,2,cv2.LINE_AA)
        for i,x in enumerate(a):out[j*64+12:j*64+51,44+i*182:220+i*182]=x
    cv2.imwrite(str(R/'panel2.png'),out)
    (R/'key2.json').write_text(json.dumps(key,indent=2))
if __name__=='__main__':main()
