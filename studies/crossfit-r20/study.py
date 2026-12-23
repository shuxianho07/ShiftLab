"""Standalone CPU experiment. No fetch, no policy shares trained parameters."""
import hashlib,sys,itertools,time,json,platform,importlib.util as ilu,importlib.metadata as meta
from pathlib import Path
import numpy as np,pandas as pd
from policy import learn,MAC,FORWARD
from experiment import Adam,MLP,Direct,STEPS,other,models
from training import datasets
import threadpoolctl
T=np.array(STEPS,dtype=int)
METHODS=['full','pair','ridge2']
CAP={'full':1.,'pair':.5,'ridge2':.625}
PROBLEMS=['digits','wine','joint']
SEEDS=list(range(216,228))
NAMES=dict(digits=['p23','p24','p43','p44','p63','p64'],wine=['nonflavanoid','proanthocyanins','intensity','hue','od_ratio','proline'],joint=['odd_even','lag3','jump','energy','cubic','adjacent'])
def sha(x):return hashlib.sha256(x).hexdigest()
def keys(x):return np.array([sha(b'R16-v1'+np.asarray(z,dtype='<f8').tobytes()) for z in x])
def real(name,path):
    d=Path(ilu.find_spec('sklearn').origin).parent/'datasets/data'
    if name=='digits':
        f=d/'digits.csv.gz'
        a=np.loadtxt(f,delimiter=',')
        assert a.shape==(1797,65)
        ix=[i*8+j for i in [1,3,5,7] for j in [1,3,4,6]]
        iy=[i*8+j for i in [2,4,6] for j in [3,4]]
        held=[8,9]
    else:
        f=d/'wine_data.csv'
        a=np.loadtxt(f,delimiter=',',skiprows=1)
        assert a.shape==(178,14)
        ix=list(range(7));iy=list(range(7,13));held=[2]
    assert not set(ix)&set(iy) and np.isfinite(a).all()
    x,y,g=a[:,ix],a[:,iy],a[:,-1].astype(int)
    key=keys(x);b=np.array([int(h[:16],16)%100 for h in key])
    ood=np.isin(g,held)
    overlap=np.isin(key,key[ood])&(~ood)
    part=np.select([ood,overlap,b<65,b<85],['out','drop','train','val'],default='in')
    tab=pd.DataFrame(dict(row=np.arange(len(x)),input_hash=key,group=g,bucket=b,part=part))
    assert tab[tab.part!='drop'].groupby('input_hash').part.nunique().max()==1
    assert all((part==p).sum()>=10 for p in ['train','val','in','out'])
    tab.to_csv(path/(name+'_split.csv'),index=False)
    tx=x[part=='train'];sx=tx.std(0);mu=tx.mean(0)
    x=(x-mu)/np.where(sx>0,sx,1.)
    if name=='wine':x=np.pad(x,((0,0),(0,9)))
    desc=dict(dataset=name,file=f.name,sha256=sha(f.read_bytes()),inputs=ix,outputs=iy,held=held,
              sizes=tab.part.value_counts().to_dict(),train_mean=mu.tolist(),train_sd=sx.tolist(),units=NAMES[name])
    return desc,{p:(x[part==p].copy(),y[part==p].copy()) for p in ['train','val','in','out']}
def syn(seed):
    x,v,t=datasets(np.random.default_rng([20261218,9357,seed]))
    def tgt(z):
        return np.column_stack([z[:,::2].mean(1)-z[:,1::2].mean(1),
         (z[:,3:]*z[:,:-3]).mean(1),np.abs(np.diff(z,axis=1)).max(1),
         (z*z).mean(1),(z**3).mean(1),((z[:,1:]>0)&(z[:,:-1]>0)).mean(1)])
    sets=dict(train=x,val=v,iid=t['iid'],pos80=t['pos80'],scale=t['iid']*np.sqrt(3.),joint=t['high80'])
    assert np.array_equal(np.sort(sets['iid'],axis=0),np.sort(sets['pos80'],axis=0))
    assert np.array_equal(np.sort(sets['scale'],axis=0),np.sort(sets['joint'],axis=0))
    assert not set(keys(x)) & set(keys(v))
    seen=set(keys(x)) | set(keys(v))
    assert all(not seen.intersection(keys(a)) for p,a in sets.items() if p not in ['train','val'])
    return {p:(a,tgt(a)) for p,a in sets.items()}
def runner(method,seed,x,y,v,vy,coef):
    t0=time.perf_counter_ns(); cpu=time.process_time_ns()
    init=np.random.default_rng([20261218,9358,seed]).integers(2**32,size=12)
    batch=int(init[-1]);pool={}
    entrants=[0,3] if method=='pair' else [0,1,2,3]
    noise=np.random.default_rng(int(init[2])).normal(0,np.sqrt(2/16),(66,16)).T
    for i in entrants:
        if i==0: a=[(MLP(16,64,6,int(init[0])),list(range(6)))]
        else:
            w=[53,66,65][i-1]
            tr=MLP(16,w,5,int(init[3]));tr.p[0]=noise[:,:w].copy()
            hd=MLP(16,17,1,int(init[1])) if i==1 else Direct(int(init[1]),i-1)
            a=[(tr,other),(hd,[3])]
        pool[i]=[(Adam(model,batch),col,y[:,col]) for model,col in a]
    def fit(i,end):
        for opt,c,ys in pool[i]:opt.train_to(x,ys,end)
        z=np.empty_like(vy)
        for opt,c,_ in pool[i]:z[:,c]=opt.model.predict(v)
        return float(np.sqrt(((z-vy)**2).mean(0)).mean())
    valcost=len(v)*FORWARD
    full=int(128*T@MAC+valcost.sum());cap=CAP[method]
    used=np.zeros(4,dtype=int)
    early=np.full(4,np.nan);valid=early.copy()
    if method=='ridge2':
        used=T//4
        for i in entrants:early[i]=fit(i,used[i])
        u,sd,b,w=coef
        final=np.argsort((early-u)/sd@w+b,kind='stable')[:2].tolist()
        vc=int(valcost.sum()+16)
    else:final=entrants;vc=0
    vc+=int(valcost[final].sum());used[final]=T[final]
    while int(used@MAC)*128+vc>int(full*cap):
        i=max(sorted(final),key=lambda k:used[k]*MAC[k]);used[i]-=1
    for i in final:valid[i]=fit(i,used[i])
    pick=min(final,key=lambda j:valid[j])
    cpu=(time.process_time_ns()-cpu)*1e-6;wall=(time.perf_counter_ns()-t0)*1e-6
    assert all(learner.step==used[j] for j in entrants for learner,_,_ in pool[j])
    rec=dict(chosen=models[pick],finalists='|'.join(map(str,final)),mac_train=int(used@MAC)*128,mac_eval=vc,
         mac_max=full,cap=cap,forward=int(FORWARD[pick]),wall_ms=wall,cpu_ms=cpu)
    for i in range(4):rec.update({f'step{i}':used[i],f'early{i}':early[i],f'val{i}':valid[i]})
    return rec,[(a.model,c) for a,c,_ in pool[pick]]
def run(path):
    path.mkdir(exist_ok=False)
    pools=threadpoolctl.threadpool_info()
    assert pools and all(p['num_threads']==1 for p in pools)
    info=dict(python=platform.python_version(),arch=platform.machine(),libraries={m:meta.version(m) for m in ['numpy','pandas','scikit-learn','threadpoolctl']},
        blas=[{k:p.get(k) for k in ['num_threads','internal_api','version','architecture']} for p in pools])
    (path/'device.json').write_text(json.dumps(info,indent=2))
    coef=learn()
    allreal={};sources=[]
    for name in PROBLEMS[:2]:
        desc,allreal[name]=real(name,path);sources.append(desc)
    (path/'sources.json').write_text(json.dumps(sources,indent=2))
    print([(s['dataset'],s['sizes']) for s in sources],flush=True)
    # Warm all three methods on a distinct synthetic world, with no test scoring.
    u=syn(4001);x,y=u['train'];v,vy=u['val']
    for m in METHODS:runner(m,4001,x,y,v,vy,coef)
    data=[];trained=[];norm=[];orders=list(itertools.permutations(METHODS))
    for j,name in enumerate(PROBLEMS):
        for i,seed in enumerate(SEEDS):
            d=allreal[name] if name in allreal else syn(seed)
            x,y=d['train'];v,vy=d['val'];mu=y.mean(0);sd=y.std(0)
            assert (sd>1e-8).all()
            norm.append(dict(problem=name,seed=seed,train_hash=sha(x.tobytes()),val_hash=sha(v.tobytes()),**{f'mean{k}':mu[k] for k in range(6)},**{f'sd{k}':sd[k] for k in range(6)}))
            for order,m in enumerate(orders[(i+2*j)%6]):
                rec,net=runner(m,seed,x,(y-mu)/sd,v,(vy-mu)/sd,coef)
                key=dict(problem=name,seed=seed,method=m)
                data.append(dict(**key,order=order,**rec));trained.append((key,net,mu,sd))
            print(name,seed,'selected',flush=True)
    pd.DataFrame(data).to_csv(path/'decisions.csv',index=False)
    pd.DataFrame(norm).to_csv(path/'scaling.csv',index=False)
    # Separate second pass after ALL decisions. No test score is fed back.
    records=[];loss={};last=None
    for key,net,mu,sd in trained:
        name=key['problem'];seed=key['seed']
        if last!=(name,seed):
            d=allreal[name] if name in allreal else syn(seed)
            last=(name,seed)
        for domain,(a,b) in d.items():
            if domain in ['train','val']:continue
            z=np.empty_like(b)
            for model,c in net:z[:,c]=model.predict(a)
            sq=(z-(b-mu)/sd)**2
            assert np.isfinite(sq).all()
            if name!='joint':loss[f'{name}_{seed}_{key["method"]}_{domain}']=sq
            records.append(dict(**key,domain=domain,n=len(sq),**{f'sse{k}':s for k,s in enumerate(sq.sum(0))}))
    np.savez_compressed(path/'real_sq.npz',**loss)
    pd.DataFrame(records).to_csv(path/'scores.csv',index=False)
    print('completed',len(data),len(records))
if __name__=='__main__':run(Path(sys.argv[1]))
