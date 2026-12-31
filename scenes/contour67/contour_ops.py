"""Render a portable shape program without reading the training bank."""
from mathops import cv,np,resize,distance,blur,gray
from flow import deform
import base64

def shape(p,donor,pigment):
    recipe=p['prototype']
    buf=np.frombuffer(base64.b64decode(recipe['packed']),np.uint8)
    target=np.unpackbits(buf).reshape(192,192)>0
    if p['reflect']:target=target[:,::-1].copy()
    raw,inside,_=deform(target,donor,pigment,p.get('pull',1.0))
    return raw,inside,0.

def detail(raw,inside,gain):
    # Luminance-only local contrast, plus a two-pixel inner rim. Do not grow the mask.
    y=gray(raw.astype('f'))
    band=.7*(y-blur(y,1.7))+.42*(y-blur(y,6.))
    rim=np.exp(-np.maximum(0,distance(inside)-1)**2/3.)
    return raw+gain*(np.clip(band,-32,32)-31*rim)[:,:,None]
