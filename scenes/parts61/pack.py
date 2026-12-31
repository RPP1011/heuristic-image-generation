from draw import *
def main():
    e=Painter('learned')
    with zipfile.ZipFile('examples.zip','w',zipfile.ZIP_DEFLATED) as z:
        for g,i in [('focus',0),('fresh',0),('natural',0),('focus',36)]:
            prompt=read('holdout' if g=='fresh' else g)[i]
            p=embed(e,e.plan(prompt['text'],prompt['seeds'][0]))
            f=Path('examples',g+f'-{i:02d}.png')
            export(f,p)
            assert p['sha256']==read(g+'_learned')[f'{i:02d}-0']['sha']
            for file in (f,f.with_suffix('.json')):z.write(file,file.name)
    print('PACKED')
if __name__=='__main__':main()