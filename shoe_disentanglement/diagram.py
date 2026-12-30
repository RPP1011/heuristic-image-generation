import numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from pathlib import Path
import json
names=['X position','Y position','Width','Height','Tilt','Bend','Brightness','Red / blue','Green / mag.','Contrast','Right light','Lower light','Area','Edges','Color range','Skew']
g=np.r_[np.eye(12),-np.eye(12)]*.6
t=np.pad(g,((0,0),(0,4)))
a=np.load('refresh.npz')['delta']
extended=np.load('extended.npz')['delta']
b=extended.reshape(132,2,16,16)[:,:,:12,:].reshape(132,24,16)
def score(q,goal):
  mask=abs(q-goal).max(-1)<=.15
  return dict(ok=int(mask.sum()),count=int(mask.size),rate=float(mask.mean()),per_trait=dict(zip(names,mask.reshape(-1,len(goal)//2).mean(0).tolist())))
report={'same_12_only':score(b[:,:,:12],g),'same_12_all_checks':score(b,t),'all_16':score(extended,np.r_[np.eye(16),-np.eye(16)]*.6)}
print(report)
Path('extended_scores.json').write_text(json.dumps(report,indent=2))
bg='#f9f8f4';ink='#152d29';muted='#485853'
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':ink,'xtick.color':muted,'ytick.color':muted})
fig=plt.figure(figsize=(12,7.25),facecolor=bg)
fig.text(.029,.937,'How much changes when you move one slider?',fontsize=21,weight='bold')
fig.text(.03,.883,'Each column is one requested edit. A perfectly isolated edit would leave only the diagonal colored.',fontsize=12,color=muted)
cmap=colors.LinearSegmentedColormap.from_list('map',['#fafaf7','#cae7df','#69b9a8','#217765','#093c36'])
for j,(q,heading) in enumerate([(a[:,0],'Single PCA direction'),(a[:,4],'12 controls'),(b,'16 controls')]):
  ax=fig.add_axes([.14+.28*j,.213,.251,.548])
  effect=abs(q).reshape(-1,12,16).mean(0).T
  im=ax.imshow(effect,cmap=cmap,aspect='auto',vmin=0,vmax=.60,interpolation='nearest')
  ax.set_xticks(range(12),['X','Y','W','H','T','B','L','R','G','C','→','↓'])
  ax.set_yticks(range(16),names if j==0 else ['']*16)
  ax.set_yticks(np.arange(.5,16,1),minor=True)
  ax.set_xticks(np.arange(.5,12,1),minor=True)
  ax.grid(which='minor',color='white',linewidth=.85)
  ax.tick_params(axis='both',which='both',length=0,pad=4)
  ax.axhline(11.5,color='#b95b2e',lw=1.65)
  ax.set_title(heading,fontsize=14,weight='bold',pad=10)
  for s in ax.spines.values():s.set_color('#ced7d2')
bar=fig.colorbar(im,cax=fig.add_axes([.14,.118,.29,.019]),orientation='horizontal',ticks=[0,.15,.3,.45,.6])
bar.outline.set_visible(False)
fig.text(.46,.12,'Mean absolute change in within-style standard deviations',fontsize=11)
fig.text(.03,.026,'Below the orange line are four properties held out of the 12-control fit. All methods use the same 3,168 edits.',fontsize=11,color=muted)
fig.savefig('feature_response.png',dpi=145)
