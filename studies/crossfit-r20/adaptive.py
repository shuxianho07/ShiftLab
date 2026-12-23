"""A receives probe scores. B selects outputs. Test data are never provided to these routines."""
import numpy as np
from experiment17 import call as r17
from study import Adam,MLP
METHODS=['linear','cheap','gate','pilot','force','R17']
F=1408
STEP=3200*128
PILOT=150
def error(z,y):return np.sqrt(np.mean((z-y)**2,axis=0))
def cost(n,v,p):return n*(p*p+6*p)+2*p**3+12*p**2+v*6*p
def featurize(x,kind,param):
    if kind=='sq':return np.column_stack([x,x*x])
    if kind=='rf':return np.column_stack([x,np.tanh(x@param[0]+param[1])])
    return x
def interp(z,meta):
    x=z*np.asarray(meta['xstd'])+meta['xmean']
    if meta['tasks'][0]=='p11':
        m=x[:,:15].reshape(-1,3,5)
        a=((m[:,1:,1:4]+m[:,:-1,1:4])/2).reshape(-1,6)
    else:
        m=x.reshape(-1,4,4);a=((m[:,1:,1:3]+m[:,:-1,1:3])/2).reshape(-1,6)
    return (a-meta['ymean'])/meta['ystd']
def predict(kind,obj,x):
    if kind=='mean':return np.zeros((len(x),6))
    if kind=='near':return interp(x,obj)
    if kind=='net':return obj.predict(x)
    if kind=='old':
        tag,net=obj
        if tag=='direct':return x@net[0]+net[1]
        p=np.empty((len(x),6))
        for model,c in net:p[:,c]=model.predict(x)
        return p
    p,w,b=obj
    return featurize(x,kind,p)@w+b
def fit(x,y,kind):
    param=None
    if kind=='rf':
        rng=np.random.default_rng(1901)
        param=(rng.normal(0,.25,(16,64)),rng.normal(0,.5,64))
    a=featurize(x,kind,param)
    mu=a.mean(0);ym=y.mean(0);a=a-mu
    w=np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@(y-ym))
    return param,w,ym-mu@w
def cheap_cost(n,v,spatial):
    return sum(cost(n,v,p) for p in (16,32,80))+(n+v)*(16+16*64)+int(spatial)*12*v
def run(name,seed,train,coef):
    x,y,v,t,meta=train
    n=len(x);nv=len(v);na=meta['A'];nb=meta['B']
    spatial=len(meta.get('xmean',[]))==16
    full=1965775744+5609*nv
    log=dict(n=n,a=na,b=nb,full_mac=full,launched=0,finished=0,steps=0,screen=0)
    A={};B={}
    if name=='R17':
        r,model,_=r17('mix',seed,x,y,v,t,coef)
        mac=r['mac_train']+r['mac_eval']+r['linear_mac']
        assert mac<=full/2
        log.update(mac=mac,finished=1,launched=1,steps=r['step0']+r['step3'],r17_pick=r['chosen'],
                   r17_d=r['linear_val'],r17_s=r['val0'],r17_q=r['val3'],old0=r['step0'],old3=r['step3'])
        return log,{'old':(r['chosen'],model)},['old']*6,A,B
    if name=='linear':
        return dict(log,mac=cost(n,0,16)),{'lin':fit(x,y,'lin')},['lin']*6,A,B
    bank={'lin':fit(x,y,'lin'),'mean':None,'sq':fit(x,y,'sq')}
    if spatial:bank['near']=meta
    bank['rf']=fit(x,y,'rf')
    expense=cheap_cost(n,nv,spatial)
    # All cheap candidates have been fitted before any network is launched.
    for k,m in bank.items():
        z=predict(k,m,v)
        A[k]=error(z[:na],t[:na])
        B[k]=error(z[na:],t[na:])
    target=min(1200,(full//4-expense-F*nv)//STEP)
    assert target>PILOT and nv==na+nb
    log['max_step']=target
    base=np.min([a for k,a in A.items() if k!='rf'],axis=0)
    def network():
        init=np.random.default_rng([20261218,9358,seed]).integers(2**32,size=12)
        return Adam(MLP(16,64,6,int(init[0])),int(init[-1]))
    if name=='pilot':
        net=network();net.train_to(x,y,PILOT)
        A['trial']=error(net.model.predict(v[:na]),t[:na])
        expense+=PILOT*STEP+na*F;log.update(steps=PILOT,launched=1)
    if name in ['pilot','gate']:
        candidate=A['trial' if name=='pilot' else 'rf']
        signals=base-candidate>=np.maximum(.02,.05*base)
        log['screen']=sum(int(a)<<i for i,a in enumerate(signals))
    if name=='force' or log['screen']>0:
        if name!='pilot':net=network()
        expense+=(target-net.step)*STEP+nb*F
        net.train_to(x,y,target)
        assert net.step==target
        bank['net']=net.model
        B['net']=error(net.model.predict(v[na:]),t[na:])
        log.update(launched=1,finished=1,steps=target)
    assert expense<=full//4
    log['mac']=expense
    picked=[]
    for j in range(6):
        best=min((k for k in B if k!='net'),key=lambda k:B[k][j])
        if B['lin'][j]-B[best][j]<.01:best='lin'
        if 'net' in B and B[best][j]-B['net'][j]>=.01:best='net'
        picked.append(best)
    log['net_used']=picked.count('net')
    return log,{k:bank[k] for k in set(picked)},picked,A,B
def infer(models,picked,x):
    z=np.empty((len(x),6))
    for k,m in models.items():
        cols=[i for i,j in enumerate(picked) if k==j]
        z[:,cols]=predict(k,m,x)[:,cols]
    return z
