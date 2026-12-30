from round7.editor import *
import json
s=load()
n=0
for file in ['draws','fresh']:
    a=dict(np.load(D/(file+'.npz')))
    src=a['original' if file=='draws' else 'src']
    if file=='draws':np.testing.assert_array_equal(src,s['frozen'])
    for i,z in enumerate(a['z']):
        np.testing.assert_array_equal(edit(s,z)[0],src[i])
        for k in ('spacing','size','feedback','combined'):
            out=edit(s,z,**cases[k])[0]
            np.testing.assert_array_equal(out,a[k][i])
            if k=='feedback':np.testing.assert_array_equal(out[:,88:],src[i,:,88:])
            n+=1
for k in ('spacing','size','combined'):
    _,uv=frame(s,cases[k].get('separation',1),cases[k].get('scale',1))
    dy,dx=np.gradient(uv,axis=(0,1))
    det=dx[:,:,0]*dy[:,:,1]-dx[:,:,1]*dy[:,:,0]
    print(k,'minimum determinant',det.min());assert det.min()>0
e=np.load(D/'errors.npz')
assert (e['hybrid']<e['inpaint']).sum()==19
print(n,'full edits and 80 original draws exactly reproduced, with unchanged right halves for unilateral edits.')
