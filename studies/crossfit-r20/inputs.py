import numpy as np, data17 as prev, hashlib,json
from residual import challenge
from study import datasets
from PIL import Image
from pathlib import Path
SEEDS=range(300,316)
OLD=['lin','energy','dense','pairs','blend','sparse','noise','noisy']
NEW=['hetero','loudblend','loudsparse','hidden']
HIGH=['noisy','hetero','loudblend','loudsparse']
SYN=OLD+NEW
ALL=SYN+['image']
def digest(b):return hashlib.sha256(b).hexdigest()
def synth(name,seed):
    if name in OLD:
        tr,t=challenge(name,seed)
    else:
        x,v,T=datasets(np.random.default_rng([20261218,9357,seed]))
        x=x[:2048];iid=T['iid'][:2048];pos=np.empty_like(iid)
        np.put_along_axis(pos,np.argsort(T['pos80'][:2048],axis=0),np.sort(iid,axis=0),axis=0)
        def w(tag):
            mat=np.random.default_rng([tag,seed]).normal(size=(16,6))
            return mat*(np.sqrt(3)/np.linalg.norm(mat,axis=0))
        W=w(19);U=w(20002)
        def y(z,k):
            a=z@W;f=np.tanh(2*a);sd=.35
            if name=='loudblend':b=f+.7*np.roll(f,-1,axis=1)
            if name=='loudsparse':b=a.copy();b[:,3]=f[:,3]+.7*f[:,4]
            if name=='hetero':b=f;sd=.10+.50*abs(z[:,:1])
            if name=='hidden':b=f+.7*np.tanh(2*z@U);sd=.03
            return b+np.random.default_rng([19001,seed,k]).normal(0,sd,size=f.shape)
        Y=y(x,0);mu=Y.mean(0);sd=Y.std(0)
        tr=x,(Y-mu)/sd,v,(y(v,1)-mu)/sd,dict(A=512,B=512)
        t={k:(z,(y(z,2)-mu)/sd) for k,z in [('iid',iid),('pos80',pos),('high80',pos*np.sqrt(3))]}
    np.testing.assert_array_equal(np.sort(t['iid'][0],axis=0),np.sort(t['pos80'][0],axis=0))
    np.testing.assert_array_equal(t['high80'][0],t['pos80'][0]*np.sqrt(3))
    tr[4]['fold']=np.random.default_rng([20020,seed]).permutation(512)%4
    assert len(set(prev.hashes(np.vstack([tr[0],tr[2],t['iid'][0]]))))==5120
    return tr,t
def image_data(out):
    import pandas as pd
    src=prev.BASE/'images'/'china.jpg'; target=prev.TERRAIN/'grace_hopper.jpg'
    desc={p.name:digest(p.read_bytes()) for p in (src,target)}
    a,i,j=prev.blocks(np.asarray(Image.open(src).convert('L')))
    b,u,v=prev.blocks(np.asarray(Image.open(target).convert('L')))
    X=[r*8+c for r in (1,3,5,7) for c in (1,3,4,6)]
    Y=[r*8+c for r in (2,4,6) for c in (3,4)]
    assert not set(X)&set(Y)
    m=np.vstack([a,b]);x=m[:,X];y=m[:,Y]
    group=np.array([f'S{r//5}_{c//8}' for r,c in zip(i-38,j)]+[f'T{r//5}_{c//8}' for r,c in zip(u,v)])
    groups=sorted(set(group[:len(i)][i>=38]),key=lambda s:digest(s.encode()))
    plan={g:(q//2%4 if q%2==0 else 4) for q,g in enumerate(groups)}
    bucket=np.array([-1 if r<=35 else (-2 if r<38 else plan[g]) for r,g in zip(i,group)]+[5]*len(b))
    h=np.array(prev.hashes(x));raw=bucket.copy()
    seen=set()
    for k in [-1,0,1,2,3,4,5]:
        idx=np.flatnonzero(bucket==k)
        bucket[idx[np.isin(h[idx],list(seen))]]=-3
        seen.update(h[idx])
    df=pd.DataFrame(dict(row=np.arange(len(m)),region=group,key=np.unique(h,return_inverse=True)[1],raw=raw,part=bucket))
    ok=df[df.part>=-1];assert ok.groupby('key').part.nunique().max()==1
    assert ok.groupby('region').part.nunique().max()==1
    df.to_csv(out/'image_map.csv',index=False)
    desc['counts']={int(k):int((bucket==k).sum()) for k in np.unique(bucket)}
    (out/'image_sources.json').write_text(json.dumps(desc,indent=2))
    tr=bucket==-1;va=(bucket>=0)&(bucket<=4);te=bucket==5;ix=np.flatnonzero(va);ix=ix[np.argsort(bucket[ix],kind='stable')]
    xm=x[tr].mean(0);xs=x[tr].std(0);ym=y[tr].mean(0);ys=y[tr].std(0)
    x=(x-xm)/xs;y=(y-ym)/ys
    na=sum(bucket[ix]<4);meta=dict(A=int(na),B=int(len(ix)-na),fold=bucket[ix][:na],xmean=xm,xstd=xs,ymean=ym,ystd=ys,tasks=prev.tasks['scene'])
    return (x[tr],y[tr],x[ix],y[ix],meta),{'external':(x[te],y[te])}
