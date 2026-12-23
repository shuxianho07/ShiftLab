"""New grouped holdouts. Local files only, no network or fetchers."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,importlib.util, json
from PIL import Image
BASE=Path(importlib.util.find_spec('sklearn').origin).parent/'datasets'
TERRAIN=Path(importlib.util.find_spec('matplotlib').origin).parent/'mpl-data/sample_data'
names=['scene','terrain','shape']
tasks={n:['p23','p24','p43','p44','p63','p64'] for n in names[:2]}
tasks['shape']=['radius','texture','perimeter','area','smoothness','compactness']
def hashes(x):return [hashlib.sha256(row.astype('<f8').tobytes()).hexdigest() for row in x]
def blocks(a):
    h,w=(q//8 for q in a.shape)
    m=a[:8*h,:8*w].reshape(h,8,w,8).transpose(0,2,1,3).reshape(-1,64).astype(float)
    i,j=np.indices((h,w)).reshape(2,-1)
    return m,i,j
def raw(n):
    if n=='shape':
        files=[BASE/'data/breast_cancer.csv']
        a=np.loadtxt(files[0],delimiter=',',skiprows=1,usecols=range(16))
        x,y=a[:,:10],a[:,10:16]
        hs=hashes(x)
        bucket=np.array([int(h[:16],16)%5 for h in hs])
        p=np.where(x[:,0]>=16,'test',np.where(bucket==0,'val','train'))
        group=np.unique(hs,return_inverse=True)[1].astype(str)
        return x,y,p,group,files
    if n=='scene':
        files=[BASE/'images'/f for f in ('china.jpg','flower.jpg')]
        a,i,j=blocks(np.array(Image.open(files[0]).convert('L')))
        b,k,l=blocks(np.array(Image.open(files[1]).convert('L')))
        m=np.vstack([a,b])
        p=np.concatenate([np.select([i<=35,i>=38],['train','val'],default='gap'),np.full(len(k),'test')])
        group=[f'a{u//8}_{v//8}' for u,v in zip(i,j)]+[f'b{u//8}_{v//8}' for u,v in zip(k,l)]
    else:
        files=[TERRAIN/'jacksboro_fault_dem.npz']
        a=np.load(files[0],allow_pickle=False)['elevation']
        m,i,j=blocks(a)
        p=np.select([j<26,(j>=28)&(j<=35),(j>=38)&(j<=49)],['train','val','test'],default='gap')
        group=[f'g{u//6}_{v//6}' for u,v in zip(i,j)]
    ix=[i*8+j for i in (1,3,5,7) for j in (1,3,4,6)]
    iy=[i*8+j for i in (2,4,6) for j in (3,4)]
    assert not set(ix)&set(iy)
    return m[:,ix],m[:,iy],p,np.array(group),files
def get(n,out):
    x,y,p,g,files=raw(n)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    h=np.asarray(hashes(x))
    orig=p.copy()
    reserved=set()
    for kind in ['test','val','train']:
        mask=p==kind
        dup=mask&np.array([z in reserved for z in h])
        p[dup]='dup'
        reserved.update(h[mask])
    t=pd.DataFrame(dict(row=np.arange(len(p)),key=np.unique(h,return_inverse=True)[1],group=g,orig=orig,part=p))
    live=t.part.isin(['train','val','test'])
    assert t[live].groupby('key').part.nunique().max()==1
    t.to_csv(out/(n+'_map.csv'),index=False)
    train=p=='train'
    def scale(a):
        mu=a[train].mean(0);sd=a[train].std(0)
        return (a-mu)/np.where(sd>0,sd,1),mu,sd
    x,xmu,xsd=scale(x);y,ymu,ysd=scale(y)
    if n=='shape':x=np.pad(x,((0,0),(0,6)))
    assert min(ysd)>0 and all(sum(p==k)>15 for k in ['train','val','test'])
    desc={'files':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},'counts':t.part.value_counts().to_dict(),
          'xmean':xmu.tolist(),'xstd':xsd.tolist(),'ymean':ymu.tolist(),'ystd':ysd.tolist(),'tasks':tasks[n],
          'test_groups':len(set(g[p=='test']))}
    return desc,{k:(x[p==k].copy(),y[p==k].copy()) for k in ['train','val','test']}
def load(out):
    meta={};sets={}
    for n in names:
        meta[n],sets[n]=get(n,out)
    (out/'sources.json').write_text(json.dumps(meta,indent=2))
    return sets
if __name__=='__main__':
    import sys
    d=Path(sys.argv[1]);d.mkdir(exist_ok=False);load(d)
    for n,row in json.loads((d/'sources.json').read_text()).items():
        print(n,row['counts'],row['test_groups'])
