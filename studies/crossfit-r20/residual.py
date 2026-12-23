from adaptive import *
from data19 import synth
def knot(a):
    # Hat basis with constant tails, 17 nodes per output.
    u=np.clip((a+3)*16/6,0,16)
    return np.maximum(1-np.abs(u[:,None]-np.arange(17)),0)
def calibrate(lin,x,y):
    score=predict('lin',lin,x);mu=score.mean(0);sd=score.std(0)
    z=(score-mu)/np.maximum(sd,1e-8);ws=[]
    for j in range(6):
        a=knot(z[:,j])
        ws.append(np.linalg.solve(a.T@a+np.eye(17),a.T@y[:,j]))
    return lin,mu,sd,ws
def calibrated(obj,x,projection=None):
    lin,mu,sd,w=obj
    z=((predict('lin',lin,x) if projection is None else projection)-mu)/np.maximum(sd,1e-8)
    return np.column_stack([knot(z[:,j])@w[j] for j in range(6)])
def cc(n,v):
    return 96*n+6*(n*(17**2+17)+2*17**3+2*17**2+17*v)+6*17*(n+v)
def revise(method,seed,tr,coef):
    if method=='original':return run('gate',seed,tr,coef)
    x,y,v,t,meta=tr
    n=len(x);nv=len(v);na=int(meta['A']);nb=int(meta['B'])
    spatial=len(meta.get('xmean',[]))==16
    full=1965775744+5609*nv
    expense=cheap_cost(n,nv,spatial)+cc(n,nv)
    stop=min(1200,(full//4-expense-nv*F)//STEP)
    assert stop>150
    bank={'lin':fit(x,y,'lin'),'mean':None,'sq':fit(x,y,'sq')}
    if spatial:bank['near']=meta
    bank['rf']=fit(x,y,'rf')
    bank['curve']=calibrate(bank['lin'],x,y)
    A={};B={}
    for k,m in bank.items():
        z=predict(k,m,v) if k!='curve' else calibrated(m,v,projection)
        if k=='lin':projection=z
        A[k]=error(z[:na],t[:na]);B[k]=error(z[na:],t[na:])
    base=np.min([a for k,a in A.items() if k!='rf'],axis=0)
    score=base-A['rf']>=np.maximum(.02,.05*base)
    mask=sum(int(b)<<i for i,b in enumerate(score))
    extra=0
    if method=='residual':
        ref=np.min([a for k,a in A.items() if k!='curve'],axis=0)
        add=((ref-A['curve'])>=np.maximum(.02,.05*ref))&(A['curve']>=.20)
        extra=sum(int(ok)<<i for i,ok in enumerate(add))
    go=(method=='always' or (method in ('adaptive','residual') and max(extra,mask)>0))
    def accept(k,ref,i):
        return A[ref][i]-A[k][i]>=max(.02,.05*A[ref][i]) and B[ref][i]-B[k][i]>=.01
    low=[]
    for i in range(6):
        low.append(min([k for k in bank if k=='lin' or accept(k,'lin',i)],key=lambda k:B[k][i]))
    if go:
        init=np.random.default_rng([20261218,9358,seed]).integers(2**32,size=12)
        net=Adam(MLP(16,64,6,int(init[0])),int(init[-1]))
        net.train_to(x,y,stop);assert net.step==stop
        bank['net']=net.model
        z=net.model.predict(v)
        A['net']=error(z[:na],t[:na]);B['net']=error(z[na:],t[na:])
        expense+=F*nv+STEP*stop
    pick=['net' if go and accept('net',k,i) else k for i,k in enumerate(low)]
    assert expense<=full//4
    rec=dict(n=n,a=na,b=nb,full_mac=full,launched=int(go),finished=int(go),steps=stop if go else 0,screen=mask,extra=extra,mac=expense,max_step=stop,net_used=pick.count('net'))
    return rec,{k:bank[k] for k in set(pick)},pick,A,B
def infer2(models,picked,x):
    z=np.empty((len(x),6))
    for k,m in models.items():
        cols=[i for i,j in enumerate(picked) if k==j]
        y=calibrated(m,x) if k=='curve' else predict(k,m,x)
        z[:,cols]=y[:,cols]
    return z
from study import datasets
def challenge(name,seed):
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
        if name=='clip':l=np.clip(l,-.7,.7)
        if name=='blend':l=np.tanh(2*l)+.7*np.tanh(2*np.roll(l,-1,axis=1))
        if name=='sparse':l[:,3]=np.tanh(2*l[:,3])+.7*np.tanh(2*l[:,4])
        if name=='noisy':l=np.tanh(2*l)
        if name=='noise':l=np.zeros_like(l)
        return l+np.random.default_rng([19001,seed,key]).normal(0,.35 if name=='noisy' else .03,size=l.shape)
    y=target(x,0);mu=y.mean(0);sd=y.std(0)
    meta={'A':512,'B':512}
    tests={k:(a,(target(a,2)-mu)/sd) for k,a in [('iid',iid),('pos80',pos),('high80',pos*np.sqrt(3))]}
    return (x,(y-mu)/sd,v,(target(v,1)-mu)/sd,meta),tests
