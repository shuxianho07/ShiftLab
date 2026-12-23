"""All inputs are read from locally bundled examples. No network access."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,sys,json
import data17 as old
from study import datasets
REAL=['coast','tabular','scene','terrain','shape']
SYN=['lin','energy','single','dense','pairs']
SEEDS=list(range(246,254))
def digest(x):return hashlib.sha256(x).hexdigest()
def raw19(name):
    if name=='coast':
        file=old.TERRAIN/'topobathy.npz'
        with np.load(file,allow_pickle=False) as f:a=f['topo'].astype(float)
        assert a.shape==(91,120)
        a=a[:90].reshape(18,5,24,5).transpose(0,2,1,3).reshape(-1,25)
        i,j=np.indices((18,24)).reshape(2,-1)
        p=np.select([j<=11,(j>=13)&(j<=17),j>=19],['train','val','test'],default='gap')
        p[~np.isfinite(a).all(axis=1)]='omit'
        u=[i*5+j for i in (0,2,4) for j in range(5)]+[5]
        t=[i*5+j for i in (1,3) for j in (1,2,3)]
        assert not set(u)&set(t)
        x=a[:,u];y=a[:,t]
        group=np.array([f'{i1//3}_{j1//3}' for i1,j1 in zip(i,j)])
        labels=['p11','p12','p13','p31','p32','p33']
    else:
        file=old.BASE/'data/diabetes_data_raw.csv.gz'
        a=np.loadtxt(file);assert a.shape==(442,10) and np.isfinite(a).all()
        x=a[:,:4];y=a[:,4:]
        hs=old.hashes(x)
        bucket=np.array([int(h[:16],16)%4 for h in hs])
        p=np.where(x[:,2]>=30,'test',np.where(bucket==0,'val','train'))
        group=np.unique(hs,return_inverse=True)[1].astype(str)
        labels=['s'+str(i) for i in range(1,7)]
    return file,x,y,p,group,labels
def newdata(name,out):
    file,x,y,p,g,labels=raw19(name)
    h=np.asarray(old.hashes(x));orig=p.copy()
    used=set()
    for part in ['test','val','train']:
        ix=p==part
        p[ix&np.isin(h,list(used))]='dup'
        used.update(h[ix])
    table=pd.DataFrame(dict(row=np.arange(len(p)),key=np.unique(h,return_inverse=True)[1],group=g,orig=orig,part=p))
    table.to_csv(out/(name+'_map.csv'),index=False)
    def trans(a):
        mu=a[p=='train'].mean(0);sd=a[p=='train'].std(0)
        return (a-mu)/np.where(sd>0,sd,1),mu,sd
    x,xm,xs=trans(x);y,ym,ys=trans(y)
    assert min(ys)>1e-9
    if name=='tabular':x=np.pad(x,((0,0),(0,12)))
    meta=dict(files={file.name:digest(file.read_bytes())},counts=table.part.value_counts().to_dict(),
              xmean=xm.tolist(),xstd=xs.tolist(),ymean=ym.tolist(),ystd=ys.tolist(),tasks=labels)
    return meta,{k:(x[p==k].copy(),y[p==k].copy()) for k in ['train','val','test']}
def real(out):
    out.mkdir()
    desc={};allreal={}
    for n in REAL:
        meta,ds=(newdata if n in REAL[:2] else old.get)(n,out)
        df=pd.read_csv(out/(n+'_map.csv'),dtype={'group':str})
        assert df[df.part.isin(['train','val','test'])].groupby('key').part.nunique().max()==1
        groups=df[df.part=='val'].group.values
        ga=sorted(set(groups),key=lambda v:digest(('R19A'+v).encode()))[::2]
        a=np.isin(groups,ga)
        df['stage']=df.part
        df.loc[df.part=='val','stage']=np.where(a,'A','B')
        df.to_csv(out/(n+'_map.csv'),index=False)
        x,y=ds['train'];v,w=ds['val']
        assert min(sum(a),sum(~a))>8 and all(np.isfinite(m).all() for m in [x,y,v,w,*ds['test']])
        assert not (set(groups[a])&set(groups[~a]))
        # Put A first. R17 reads the combined validation sample.
        perm=np.r_[np.where(a)[0],np.where(~a)[0]]
        meta.update(A=int(a.sum()),B=int((~a).sum()),test_groups=int(df[df.part=='test'].group.nunique()))
        desc[n]=meta
        allreal[n]=((x,y,v[perm],w[perm],meta),{'test':ds['test']})
    (out/'inputs.json').write_text(json.dumps(desc,indent=2,ensure_ascii=False))
    return allreal
def synth(name,seed):
    x,v,t=datasets(np.random.default_rng([20261218,9357,seed]))
    x=x[:2048];iid=t['iid'][:2048]
    pos=np.empty_like(iid)
    np.put_along_axis(pos,np.argsort(t['pos80'][:2048],axis=0),np.sort(iid,axis=0),axis=0)
    assert np.array_equal(np.sort(iid,axis=0),np.sort(pos,axis=0))
    w=np.random.default_rng([19,seed]).normal(size=(16,6));w*=np.sqrt(3)/np.linalg.norm(w,axis=0)
    def target(z,key):
        l=z@w
        if name=='energy':l[:,3]=((z*z).mean(1)-1/3)/np.sqrt(4/(45*16))
        if name=='single':l[:,3]=np.tanh(2*l[:,3])
        if name=='dense':l=np.tanh(2*l)
        if name=='pairs':l=z[:,:12:2]*z[:,1:12:2]
        return l+np.random.default_rng([19001,seed,key]).normal(0,.03,size=l.shape)
    y=target(x,0);mu=y.mean(0);sd=y.std(0)
    meta={'A':512,'B':512}
    tests={k:(a,(target(a,2)-mu)/sd) for k,a in [('iid',iid),('pos80',pos),('high80',pos*np.sqrt(3))]}
    return (x,(y-mu)/sd,v,(target(v,1)-mu)/sd,meta),tests
if __name__=='__main__':
    inp=real(Path(sys.argv[1]))
    for p,((x,y,v,vy,m),t) in inp.items():print(p,len(x),m['A'],m['B'],len(t['test'][0]),m['counts'])
    for p in SYN:synth(p,SEEDS[0])
