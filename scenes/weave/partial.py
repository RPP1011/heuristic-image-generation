"""Can any of the three known source photographs account for the output's local structure?"""
from weave import *
from concurrent.futures import ThreadPoolExecutor
from audit import metrics
from PIL import Image,ImageDraw,ImageFont
import io
def main():
    prompts=read('holdout')
    H={**read('fresh_hashes'),**read('extra/fresh_hashes')}
    A=read('weave_trace')
    K=read('extra/cut_trace')
    R=read('relay_trace')
    names=['weave','relay','cut','reference','retrieval','tandem']
    def photo(m,k):
        root=Path('extra') if m=='cut' else Path('.')
        data=(root/'fresh'/m/(k+'.png')).read_bytes()
        assert sha(data)==H[m][k][0]
        return data
    def worker(k):
        i,j=map(int,k.split('-'))
        ids=A[k]['ids']
        seed=prompts[i]['seeds'][j]
        assert ids==K[k]['ids']==R[k]['ids']
        candidates=[]
        for slot,idx in enumerate(ids):
            src=image(idx)
            g=guide(src,128,seed)
            c=[zoom(src,128),g,zoom(guide(src,256,seed),128)]
            # Also check Relay's moved foreground, only on its valid support.
            note=R[k]['levels'][0]
            candidates.append(c)
        out={}
        for m in names:
            y=zoom(cv.imdecode(np.frombuffer(photo(m,k),np.uint8),1).astype('f'),128)
            x=gray(y)/255.
            best=[]
            matches=[]
            for slot,c in enumerate(candidates):
                best.append(max(metrics(g,y)['ssim'] for g in c))
                masks=[]
                for g in c:
                    d=(gray(g)/255.-x)**2
                    masks.append(d.reshape(16,8,16,8).mean((1,3))<.05**2)
                if not slot and note['applied']:
                    M=np.array(note['affine'])
                    q=cv.warpAffine(gray(c[1])/255.,M,(128,128),borderMode=cv.BORDER_CONSTANT,borderValue=-99.)
                    masks.append(((q-x)**2).reshape(16,8,16,8).mean((1,3))<.05**2)
                matches.append(np.logical_or.reduce(masks))
            out[m+'/'+k]=dict(blocks=[int(v.sum()) for v in matches],union=int(np.logical_or.reduce(matches).sum()),ssim=best)
        return out
    with ThreadPoolExecutor(3) as pool:stats={k:v for d in pool.map(worker,sorted(A)) for k,v in d.items()}
    save('partial',stats)
    # Fixed sample over both groups, with a matching source pair.
    rows=[1,7,20,33,48,54,62,74,81,93]
    s=Image.new('RGB',(1220,len(rows)*238+90),'#f7f4ee')
    def label(x,y,t,size):
        ImageDraw.Draw(s).text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',size),fill='#173636')
    for j,h in enumerate(['Source A','Source B','Relay','Cut','SANA-Sprint']):label(15+239*j,10,h,21)
    for a,i in enumerate(rows):
        k=f'{i:02d}-0'
        y=52+a*238
        label(15,y,prompts[i]['text'][:115],15)
        n=K[k]['levels'][0]
        for j,img in enumerate([Image.fromarray(pixels(zoom(image(A[k]['ids'][n[tag]]),200))[:,:,::-1]) for tag in ['left','right']]+[Image.open(io.BytesIO(photo(m,k))).convert('RGB') for m in ['relay','cut','reference']]):
            s.paste(img.resize((200,200),Image.Resampling.LANCZOS),(15+239*j,y+25))
    label(15,s.height-35,'Seed A · Photos CC BY / BY-SA 2.0 · COCO CC BY 4.0 · See credits.json and extra/cut_trace.json',14)
    s.save('cut.jpg',quality=85)
    print('VERIFIED')
if __name__=='__main__':main()
