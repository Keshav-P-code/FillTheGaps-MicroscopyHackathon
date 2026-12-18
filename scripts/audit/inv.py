import os,sys,re,collections,numpy as np,tifffile
from PIL import Image
d=sys.argv[1]
def grp(f):
    if f.startswith('2020'): return 'A_2020_png'
    if f.startswith('2022'): return 'B_2022_tiff'
    if '(2)' in f: return 'C_NNN(2)_tiff'
    if re.match(r'^\d{3}\.gwy\.tiff',f): return 'D_NNN_tiff'
    if re.match(r'^\d{2}\.gwy\.tiff',f): return 'E_NN_tiff'
    return 'other'
rows=collections.defaultdict(list)
for f in sorted(os.listdir(d)):
    if f.endswith(('.db','.ipynb')): continue
    p=os.path.join(d,f)
    try:
        if f.endswith('png'):
            im=Image.open(p); mode=im.mode; a=np.array(im)
        else:
            with tifffile.TiffFile(p) as t:
                a=t.asarray(); pg=t.pages[0]; mode=str(pg.dtype)+f' ph{pg.photometric} spp{pg.samplesperpixel}'
                desc=pg.description[:200] if pg.description else ''
                tags={k.name:str(k.value)[:80] for k in pg.tags.values() if k.name not in('StripOffsets','StripByteCounts','TileOffsets','TileByteCounts')}
    except Exception as e:
        print('ERR',f,e); continue
    rows[grp(f)].append((f,a.shape,a.dtype,mode,a.min(),a.max(),len(np.unique(a))))
    if len(rows[grp(f)])==1 and not f.endswith('png'): print(grp(f),f,tags)
for g,r in rows.items():
    print('\n==',g,len(r))
    c=collections.Counter((s,str(dt),m) for _,s,dt,m,*_ in r); print(c)
    for x in r[:3]+r[-2:]: print('  ',x)
    print('  nunique range',min(x[6] for x in r),max(x[6] for x in r))
