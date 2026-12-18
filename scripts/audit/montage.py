import os,sys,numpy as np,tifffile,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from PIL import Image
d='.';out=sys.argv[1]
def load(f):
    if f.endswith('png'): return np.array(Image.open(f)).astype(float)
    a=tifffile.imread(f).astype(float); return a
fs=sorted(x for x in os.listdir(d) if not x.endswith(('.db','.ipynb')))
groups={'A':[f for f in fs if f.startswith('2020')],'B':[f for f in fs if f.startswith('2022')],
'C':[f for f in fs if '(2)' in f],'D':[f for f in fs if f[:3].isdigit() and f[3]=='.' ],'E':[f for f in fs if f[:2].isdigit() and f[2]=='.']}
for g,L in groups.items():
    idx=np.linspace(0,len(L)-1,min(24,len(L))).astype(int)
    fig,ax=plt.subplots(4,6,figsize=(18,10))
    for a,i in zip(ax.flat,idx):
        im=load(L[i]); 
        if im.ndim==3: a.imshow(im.astype(np.uint8))
        else: a.imshow(im,cmap='gray')
        a.set_title(L[i][:24],fontsize=7);a.axis('off')
    for a in ax.flat[len(idx):]: a.axis('off')
    plt.tight_layout();plt.savefig(f'{out}/montage_{g}.png',dpi=70);plt.close()
    print(g,len(L))
# B: is RGB grayscale?
b=load(groups['B'][0]); print('B R==G==B?',np.abs(b[...,0]-b[...,1]).max(),np.abs(b[...,1]-b[...,2]).max())
