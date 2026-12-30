from round8.transform import *
import base64,sys
def uri(a):return 'data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',a[:,:,::-1])[1]).decode()
def main():
    W.mkdir(parents=True,exist_ok=True)
    gallery=dict(np.load(D/'gallery.npz'))
    pred=dict(np.load(D/'prediction.npz'))
    gen=dict(np.load(D/'generated.npz'))
    data={k:[uri(p) for p in a] for k,a in gallery.items()}
    for k in ['simple','predicted','raw']:data[k]=[uri(p) for p in pred[k]]
    for k in ['conditional','independent']:data[k]=[uri(p) for p in gen[k][:12]]
    summary=json.loads((D/'results.json').read_text());summary.update(json.loads((D/'prediction.json').read_text()))
    rows=json.loads((D/'collection.json').read_text())[2048:2060]
    photo=[str(r['id']) for r in rows]
    export={'data':data,'score':summary,'ids':photo}
    (W/'chart.json').write_text(json.dumps(dict(rows=[data[k][:6] for k in ['original','full_6','tree_indexed_1024','tree_indexed_4096','conditional']],photo=photo)))
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
    (root/'latent_capacity.html').write_text((D/'lab.template').read_text().replace('DATA_HERE',json.dumps(export,separators=(',',':'))))
    save(W/'inspect.png',grid(gallery['original'],4))
if __name__=='__main__':main()
