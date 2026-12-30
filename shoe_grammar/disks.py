import ctypes as ct
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from concurrent.futures import ThreadPoolExecutor

def disk_programs():
    data=np.load('masks.npz')
    masks=np.unpackbits(data['bits'],axis=2)
    decompose=ct.CDLL(str(Path(__file__).with_name('encode.so').resolve())).decompose
    decompose.argtypes=[ct.c_void_p]*3
    decompose.restype=ct.c_int
    def one(mask):
        dist=np.ascontiguousarray(distance_transform_edt(mask))
        codes=np.full((64,3),-1,np.int32)
        n=decompose(mask.ctypes.data,dist.ctypes.data,codes.ctypes.data)
        return codes.astype(np.int8)
    with ThreadPoolExecutor(5) as pool:
        programs=np.stack(list(pool.map(one,masks)))
    np.save('disks.npy',programs)
    print('Disk counts',np.percentile((programs[:,:,0]>=0).sum(1),[0,1,50,99,100]))

if __name__=='__main__':disk_programs()
