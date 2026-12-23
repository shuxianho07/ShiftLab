import numpy as np
from gate import bits,overhead
def estimate(n):
    # Per fold, per target: spectral decomposition proxy, small 8d ridge,
    # residualized X covariance, transforms, normalization and predictions.
    return 24*(50*16**3+2*8**3+12*8**2)+6*n*(3*(16**2+8**2+8)+400)
def axisprobe(X,lin,za,ys,pred,fold):
    assert estimate(len(X))<=overhead(len(X))
    R=ys[:,None,:]-np.stack(list(pred.values()),axis=1)
    W=lin[1]/np.maximum(np.linalg.norm(lin[1],axis=0),1e-10)
    trace=[]
    for k in range(4):
        test=fold==k;ins=~test
        best=np.argmin((R[ins]**2).sum(0),axis=0)
        rows=[]
        for i in range(6):
            r=R[:,best[i],i];z=za[:,i]
            x=X-(X@W[:,i])[:,None]*W[:,i]
            x-=x[ins].mean(0)
            a=x[ins];wgt=r[ins]*np.tanh(z[ins])
            C=a.T@(a*wgt[:,None])
            eig,V=np.linalg.eigh((C+C.T)*.5)
            h=x@V[:,np.argmax(abs(eig))]
            h=(h-h[ins].mean())/max(1e-8,h[ins].std())
            feat=np.column_stack([z,h,np.tanh(2*z),np.tanh(2*h)]+[np.tanh(2*(z+q*h)) for q in [.75,-.75,1.5,-1.5]])
            feat=(feat-feat[ins].mean(0))/np.maximum(feat[ins].std(0),1e-8)
            A=feat[ins];c=r[ins].mean()
            b=np.linalg.solve(A.T@A+np.eye(8)*(.0025*len(A)),A.T@(r[ins]-c))
            p=feat[test]@b+c
            t=r[test]
            rows.append([best[i],len(t),t@t,(t-p)@(t-p),p@p,p@t])
        trace.append(rows)
    trace=np.array(trace);_,n,u,v,_,_=trace.sum(0).T
    base=np.sqrt(u/n);gain=base-np.sqrt(v/n)
    wins=(trace[:,:,2]>trace[:,:,3]).sum(0)
    return bits((gain>=np.maximum(.02,.05*base))&(wins>=3)),trace

from gate import *
def axis(seed,tr):
    arm='cf'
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
        mask,trace=axisprobe(v[:na],bank['lin'],(pred['lin']-mu)/np.maximum(sd,1e-8),t[:na],pred,meta['fold'])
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

