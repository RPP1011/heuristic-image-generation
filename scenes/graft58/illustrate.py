"""Selected successes and errors after inspecting rank changes. Not a random sample."""
from PIL import Image,ImageDraw,ImageFont
from plan import *
def main():
    ps=read('holdout');H=read('fresh_hashes')
    sheet=Image.new('RGB',(1330,4*304+96),'#f6f3ec')
    def label(x,y,t,n):
        ImageDraw.Draw(sheet).text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#183a3a')
    for j,m in enumerate(['pivot','blind','named','graft','reference']):
        label(16+j*261,12,'SANA-Sprint' if m=='reference' else m.title(),21)
        for z,i in enumerate([3,42,72,81]):
            key=f'{i:02d}-0';path=Path('fresh',m,key+'.png')
            assert sha(path.read_bytes())==H[m][key][0]
            y=59+z*304
            if not j:label(16,y,ps[i]['text'],16)
            with Image.open(path) as im:sheet.paste(im.convert('RGB').resize((250,250),Image.Resampling.LANCZOS),(16+j*261,y+30))
    label(16,sheet.height-32,'Selected examples · First seed · COCO and LVIS CC BY 4.0 · Adapted photos CC BY-SA 2.0 · Credits in README',14)
    sheet.save('examples.jpg',quality=90)
if __name__=='__main__':main()
