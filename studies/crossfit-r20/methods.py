from study import *
def runner(method,seed,x,y,v,vy,coef,reserved=0):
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
    while int(used@MAC)*128+vc+reserved>int(full*cap):
        i=max(sorted(final),key=lambda k:used[k]*MAC[k]);used[i]-=1
    for i in final:valid[i]=fit(i,used[i])
    pick=min(final,key=lambda j:valid[j])
    cpu=(time.process_time_ns()-cpu)*1e-6;wall=(time.perf_counter_ns()-t0)*1e-6
    assert all(learner.step==used[j] for j in entrants for learner,_,_ in pool[j])
    rec=dict(chosen=models[pick],finalists='|'.join(map(str,final)),mac_train=int(used@MAC)*128,mac_eval=vc,
         mac_max=full,cap=cap,forward=int(FORWARD[pick]),wall_ms=wall,cpu_ms=cpu)
    for i in range(4):rec.update({f'step{i}':used[i],f'early{i}':early[i],f'val{i}':valid[i]})
    return rec,[(a.model,c) for a,c,_ in pool[pick]]
