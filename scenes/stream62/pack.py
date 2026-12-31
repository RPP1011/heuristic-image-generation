from draw import *
def main():
    with zipfile.ZipFile('examples.zip','w',zipfile.ZIP_DEFLATED) as z:
        for method,g,i in [('guided','focus',0),('stream','fresh',0),('stage','focus',0),('guided','fresh',48)]:
            e=Stream(method)
            prompt=read('holdout' if g=='fresh' else g)[i]
            p=embed(e,e.plan(prompt['text'],prompt['seeds'][0]))
            f=Path('examples',method+f'-{g}-{i:02d}.png')
            export(f,p)
            assert p['sha256']==read(g+'_'+method)[f'{i:02d}-0']['sha']
            for file in (f,f.with_suffix('.json')):z.write(file,file.name)
    print('PACKED')
if __name__=='__main__':main()