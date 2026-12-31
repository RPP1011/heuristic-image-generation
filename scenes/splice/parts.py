"""Render a diagram directly from the ordinal fields and source indices."""
from PIL import Image,ImageDraw,ImageFont
from audit import unpack
from fit import *
def main():
    fields=ranks()
    choices=json.loads(gzip.decompress(Path('cuts.json.gz').read_bytes()))
    names=['cat','bus','giraffe','chair','horse','cake']
    paper=Image.new('RGB',(1370,1442),'#f8f6ef')
    d=ImageDraw.Draw(paper)
    def label(x,y,t,sz=19,face='Bold',ink='#16423b'):
        d.text((x,y),t,font=ImageFont.truetype('DejaVuSans'+('-'+face if face else '')+'.ttf',sz),fill=ink)
    label(26,14,'How much of the original object survives?',32)
    label(26,61,'Each row uses the first view and primary source. Gray shows brightness rank before color, aspect correction and pose.',19,'')
    for j,t in enumerate(['Clarity','Straight cut','Splice','Source map','Three sources','Source map']):
        label(143+204*j,114,t,19)
    colors=np.array([[239,95,52],[9,187,181],[155,103,246]])
    for i,name in enumerate(names):
        src=decode(fields[name][0])
        config=choices[name][0][0]
        y=156+i*203
        label(22,y+61,name.title(),22)
        def block(k,a,ids=None):
            rgb=np.repeat(a[:,:,None],3,axis=2) if ids is None else colors[ids]
            rgb[a==0]=[227,230,222]
            im=Image.fromarray(rgb.astype(np.uint8)).resize((185,185),Image.Resampling.NEAREST)
            paper.paste(im,(143+204*k,y))
        block(0,src[0])
        for k,m in [(1,'straight'),(2,'splice'),(4,'triple')]:
            s=config[m]
            a,ids=join(src,s['order'],s['axis'],unpack(s))
            block(k,a)
            if k>1:block(k+1,a,ids)
    label(22,1380,'Source order',17)
    for i,color in enumerate(colors):
        x=170+85*i
        d.rectangle((x,1380,x+22,1402),tuple(color))
        label(x+31,1380,str(i+1),17)
    label(430,1380,'Masked and transformed photographs from COCO train2017 · CC BY 2.0 · Credits in sources.json',16,'')
    paper.save('parts.jpg',quality=88)
if __name__=='__main__':main()
