import os,numpy as np
from PIL import Image
from scipy.interpolate import interp1d
fs=sorted(f for f in os.listdir('.') if f.startswith('2020'))
L=lambda f: np.array(Image.open(f)).astype(float)/65535
# scene cuts in A
import datetime as dt
from skimage.transform import resize
th=[resize(L(f),(50,75)) for f in fs]
z=lambda a:(a-a.mean())/(a.std()+1e-9)
c=np.array([np.mean(z(a)*z(b)) for a,b in zip(th[:-1],th[1:])])
print('A low-NCC transitions (<0.8):',[(fs[i][:24],fs[i+1][:24],round(c[i],2)) for i in np.where(c<0.8)[0]])
# anisotropy: median |d/dy| vs |d/dx| (row = fast axis?)
dy=[np.median(np.abs(np.diff(L(f),axis=0))) for f in fs[::10]]; dx=[np.median(np.abs(np.diff(L(f),axis=1))) for f in fs[::10]]
print('median |dI/dy| %.5f vs |dI/dx| %.5f'%(np.median(dy),np.median(dx)))
# row-offset artifact: std of row-medians of d/dy
def interp_rows(img,rows):
    H=img.shape[0]; f=interp1d(rows,img[rows],axis=0,kind='linear',fill_value='extrapolate',bounds_error=False); return f(np.arange(H))
def psnr(a,b): return 10*np.log10(1/np.mean((a-b)**2))
rng=np.random.default_rng(0); res={k:[] for k in ['reg_lin','rand_lin','persist','persist+resid_interp']}
idx=rng.choice(np.where(c>0.8)[0],40,replace=False)
for i in idx:
    prev,cur=L(fs[i]),L(fs[i+1]); H=cur.shape[0]
    reg=np.arange(0,H,4); reg=np.union1d(reg,[H-1]); miss=np.setdiff1d(np.arange(H),reg)
    res['reg_lin'].append(psnr(interp_rows(cur,reg)[miss],cur[miss]))
    rr=np.sort(rng.choice(H,len(reg),replace=False)); mr=np.setdiff1d(np.arange(H),rr)
    res['rand_lin'].append(psnr(interp_rows(cur,rr)[mr],cur[mr]))
    # persistence with affine intensity fit on observed rows (handles per-frame min-max normalisation)
    A_=np.c_[prev[reg].ravel(),np.ones(prev[reg].size)]; ab=np.linalg.lstsq(A_,cur[reg].ravel(),rcond=None)[0]
    p=prev*ab[0]+ab[1]; res['persist'].append(psnr(p[miss],cur[miss]))
    r=interp_rows(cur-p,reg); res['persist+resid_interp'].append(psnr((p+r)[miss],cur[miss]))
for k,v in res.items(): print(f'{k:22s} PSNR missing rows (25% rows kept): median {np.median(v):.2f}  IQR {np.percentile(v,25):.2f}-{np.percentile(v,75):.2f}')
print('--- budget sweep, regular rows; PSNR on missing rows (all / edge-region = top-10% true gradient)')
from scipy import ndimage
for step in [2,4,10,20]:
    out={k:([],[]) for k in ['interp','persist+resid']}
    for i in idx:
        prev,cur=L(fs[i]),L(fs[i+1]); H=cur.shape[0]
        reg=np.union1d(np.arange(0,H,step),[H-1]); miss=np.zeros(H,bool); miss[np.setdiff1d(np.arange(H),reg)]=True
        g=np.hypot(*np.gradient(ndimage.gaussian_filter(cur,1))); edge=(g>np.percentile(g,90))&miss[:,None]
        A_=np.c_[prev[reg].ravel(),np.ones(prev[reg].size)]; ab=np.linalg.lstsq(A_,cur[reg].ravel(),rcond=None)[0]; p=prev*ab[0]+ab[1]
        for k,rec in [('interp',interp_rows(cur,reg)),('persist+resid',p+interp_rows(cur-p,reg))]:
            out[k][0].append(psnr(rec[miss],cur[miss])); out[k][1].append(psnr(rec[edge],cur[edge]))
    print(f'keep 1/{step:2d} ({100/step:.0f}%):',' | '.join(f'{k}: all {np.median(a):.1f} edge {np.median(b):.1f}' for k,(a,b) in out.items()))
