import os,re,numpy as np,tifffile,hashlib,datetime as dt
from PIL import Image
from skimage.transform import resize
fs=sorted(x for x in os.listdir('.') if not x.endswith(('.db','.ipynb')))
def load(f):
    a=np.array(Image.open(f)) if f.endswith('png') else tifffile.imread(f)
    if a.ndim==3: a=a[...,0]
    return a.astype(float)
def grp(f):
    if f.startswith('2020'): return 'A'
    if f.startswith('2022'): return 'B'
    if '(2)' in f: return 'C'
    if re.match(r'^\d{3}\.',f): return 'D'
    return 'E'
imgs={f:load(f) for f in fs}
# exact dup
h={};
for f,a in imgs.items(): h.setdefault(hashlib.md5(a.tobytes()).hexdigest(),[]).append(f)
print('exact dup groups:',[v for v in h.values() if len(v)>1])
# A timeline
A=[f for f in fs if grp(f)=='A']
t=[dt.datetime.strptime(f[:19],'%Y-%m-%d_%H-%M-%S') for f in A]
gaps=np.diff([x.timestamp() for x in t])/60
print('A interval min: median %.1f, pct'%np.median(gaps),np.percentile(gaps,[5,25,75,95]).round(1))
seqs=[[0]]
for i,g in enumerate(gaps):
    (seqs[-1].append(i+1) if g<60 else seqs.append([i+1]))
for s in seqs: print('  seq',A[s[0]][:19],'->',A[s[-1]][:19],'n=',len(s),'median dt=%.1f'%(np.median(np.diff([t[i].timestamp() for i in s]))/60) if len(s)>1 else '')
B=[f for f in fs if grp(f)=='B']; print('B dates',sorted(set(f[:10] for f in B)))
# cross-group near-dups via NCC on 64x64 thumbnails
th={f:resize(a,(64,64),anti_aliasing=True) for f,a in imgs.items()}
def z(a): return (a-a.mean())/(a.std()+1e-9)
Z={f:z(v).ravel() for f,v in th.items()}
for g1,g2 in [('D','A'),('C','A'),('E','A'),('D','C'),('E','D'),('E','B')]:
    L1=[f for f in fs if grp(f)==g1];L2=[f for f in fs if grp(f)==g2]
    M=np.array([Z[f] for f in L1])@np.array([Z[f] for f in L2]).T/4096
    best=M.max(1); print(f'{g1} vs {g2}: max NCC per {g1} img: median {np.median(best):.3f}, frac>0.98 {np.mean(best>0.98):.2f}')
    if np.mean(best>0.98)>0: i=np.argmax(best); print('   e.g.',L1[i],L2[np.argmax(M[i])])
# consecutive frame NCC within sequences
for g in 'ACDE':
    L=[f for f in fs if grp(f)==g]
    if g=='C' or g=='D': L=sorted(L,key=lambda f:int(f[:3]))
    if g=='E': L=sorted(L,key=lambda f:int(f[:2]))
    c=[float(Z[a]@Z[b]/4096) for a,b in zip(L[:-1],L[1:])]
    print(g,'consecutive NCC median %.3f p10 %.3f'%(np.median(c),np.percentile(c,10)))
