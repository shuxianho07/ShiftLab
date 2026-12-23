from residual import fit, predict, cheap_cost, calibrate, calibrated, cc, F, STEP, Adam, MLP, error, revise, infer2
import numpy as np
from time import perf_counter_ns
METHODS=['light','always','r19','cf','exact']
def bits(x):return sum(int(b)<<i for i,b in enumerate(x))
def overhead(n):
    d=72
    return 4*(2*d**3+12*d*d)+3*n*(d*d+d*6)+n*6*d+50*n*d
def probe(za,ys,pred,fold):
    # Shape (n, number of low models, 6). All of these low models were fitted outside A.
    R=ys[:,None,:]-np.stack(list(pred.values()),axis=1)
    i,j=np.where(~np.eye(6,dtype=bool))
    z=np.column_stack([za,np.tanh(2*za),np.tanh(2*(za[:,i]+.6*za[:,j])),np.tanh(2*(za[:,i]-.6*za[:,j]))])
    assert z.shape[1]==72
    trace=[]
    for k in range(4):
        out=fold==k;ins=~out
        best=np.argmin((R[ins]**2).sum(0),axis=0)
        r=R[:,best,np.arange(6)]
        a=z[ins];mu=a.mean(0);sd=np.maximum(a.std(0),1e-8);a=(a-mu)/sd
        b=r[ins];c=b.mean(0)
        w=np.linalg.solve(a.T@a+np.eye(z.shape[1])*(.05*len(a)),a.T@(b-c))
        p=((z[out]-mu)/sd)@w+c
        t=r[out];u=(t*t).sum(0);v=((t-p)**2).sum(0)
        trace.append(np.column_stack([best,np.full(6,len(t)),u,v,(p*p).sum(0),(p*t).sum(0)]))
    trace=np.array(trace)
    _,n,u,v,_,_=trace.sum(0).T
    gain=np.sqrt(u/n)-np.sqrt(v/n);frac=1-v/np.maximum(u,1e-20)
    wins=(trace[:,:,2]>trace[:,:,3]).sum(0)
    return bits((gain>=.005)&(frac>=.025)&(wins>=3)),trace
def run(arm,seed,tr):
    if arm=='exact':
        rec,bank,pick,A,B=revise('residual',seed,tr,None)
        return dict(rec,probe_ms=0.,probe_mask=-1),bank,pick,A,B,None
    x,y,v,t,meta=tr;n=len(x);nv=len(v);na=meta['A'];nb=meta['B'];spatial='xmean' in meta
    full=1965775744+5609*nv
    charge=cheap_cost(n,nv,spatial)+cc(n,nv)
    stop=min(1200,(full//4-charge-nv*F-overhead(na))//STEP)
    assert stop>150
    bank={'lin':fit(x,y,'lin'),'mean':None,'sq':fit(x,y,'sq')}
    if spatial:bank['near']=meta
    bank['rf']=fit(x,y,'rf');bank['curve']=calibrate(bank['lin'],x,y)
    A={};B={};pred={}
    for k,m in bank.items():
        z=calibrated(m,v,projection) if k=='curve' else predict(k,m,v)
        if k=='lin':projection=z
        pred[k]=z[:na];A[k]=error(z[:na],t[:na]);B[k]=error(z[na:],t[na:])
    def strong(k):
        u=np.min([a for j,a in A.items() if j!=k],axis=0)
        return (u-A[k])>=np.maximum(.02,.05*u)
    rf=bits(strong('rf'));extra=bits(strong('curve')&(A['curve']>=.20))
    mask=-1;trace=None;ms=0.
    if arm=='cf' and not rf:
        tic=perf_counter_ns();_,mu,sd,_=bank['curve']
        mask,trace=probe((pred['lin']-mu)/np.maximum(sd,1e-8),t[:na],pred,meta['fold'])
        ms=(perf_counter_ns()-tic)/1e6;charge+=overhead(na)
    go=arm=='always' or (arm=='cf' and (rf or mask>0)) or (arm=='r19' and (rf or extra))
    go=bool(go)
    def accept(k,o,i):
        return A[o][i]-A[k][i]>=max(.02,.05*A[o][i]) and B[o][i]-B[k][i]>=.01
    low=[min([k for k in bank if k=='lin' or accept(k,'lin',i)],key=lambda k:B[k][i]) for i in range(6)]
    if go:
        init=np.random.default_rng([20261218,9358,seed]).integers(2**32,size=12)
        net=Adam(MLP(16,64,6,int(init[0])),int(init[-1]))
        net.train_to(x,y,stop);assert net.step==stop
        bank['net']=net.model
        z=net.model.predict(v)
        A['net']=error(z[:na],t[:na]);B['net']=error(z[na:],t[na:])
        charge+=F*nv+STEP*stop
    pick=['net' if go and accept('net',k,i) else k for i,k in enumerate(low)]
    assert charge<=full//4
    rec=dict(n=n,a=na,b=nb,full_mac=full,launched=int(go),finished=int(go),steps=stop if go else 0,screen=rf,extra=extra,mac=charge,max_step=stop,net_used=pick.count('net'),probe_mask=mask,probe_ms=ms)
    return rec,{k:bank[k] for k in set(pick)},pick,A,B,trace
