"""Time the unchanged Tandem editor in a single browser."""
from render import *
import psutil
def run():
    H={};T={}
    dest=Path('fresh/tandem')
    dest.mkdir(exist_ok=True,parents=True)
    proc=psutil.Process()
    with browser() as p:
        for row in read('holdout.json'):
            i=row['index']
            for j,seed in enumerate(row['seeds']):
                k=f'{i:02d}-{j}'
                start=perf_counter()
                data,r,_=draw(p,row['text'],seed,'tandem')
                (dest/(k+'.png')).write_bytes(data)
                dur=perf_counter()-start
                rss=sum(z.memory_info().rss for z in [proc,*proc.children(recursive=True)] if z.is_running())
                T[k]=[round(1000*dur,3),rss,0]
                H[k]=[sha(data),int(r['plan']['tandem']['active'])]
            if i%10==0:print(i,T[k],flush=True)
    write('tandem_hashes.json',H)
    write('tandem_time.json',T)
if __name__=='__main__':run()
