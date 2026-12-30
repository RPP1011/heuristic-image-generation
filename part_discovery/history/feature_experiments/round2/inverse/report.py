from decode_photo import *
import base64
def as_png(rgb):
    return base64.b64encode(cv2.imencode('.png',rgb[:,:,::-1])[1]).decode()
def report():
    ids=load('groups')['validate']
    examples={};measure={}
    for npz,ms in [('preview','metrics'),('previews_continuous','continuous'),('previews_compact','compact')]:
        data=json.loads((root/(ms+'.json')).read_text())
        d=np.load(root/(npz+'.npz'))
        assert ids==d['ids'].tolist()==data['ids']
        for k,v in data['results'].items():
            a=d[k];m=np.mean(v,axis=0)
            measure[k]=m.tolist()
            samples=np.stack([metrics(img,target(i)) for img,i in zip(a,ids)])
            np.testing.assert_allclose(samples,v,atol=1e-5)
            examples[k]=a[:12].copy()
    for j in [0,3,8]:
        chk=reconstruct('photos/'+str(ids[j])+'.jpg')
        for k,v in chk.items():np.testing.assert_array_equal(v,examples[k][j])
    print('Metric replay and 33 standalone decoder checks passed')
    examples['source']=np.stack([target(i) for i in ids[:12]])
    (root/'summary.json').write_text(json.dumps(measure,indent=2))
    (root/'gallery_data.json').write_text(json.dumps({'ids':ids[:12],'metrics':measure,'images':{k:[as_png(a) for a in v] for k,v in examples.items()}}))
if __name__=='__main__':report()
