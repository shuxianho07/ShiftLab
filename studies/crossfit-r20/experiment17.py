from pathlib import Path
import sys,json,time,platform,importlib.metadata as meta
import numpy as np,pandas as pd,threadpoolctl
from data17 import load,names
from methods import runner
from policy import learn
SEEDS=range(228,238)
METHODS=['full','pair','ridge2','direct','mix']
def direct(x,y,v,vy):
    tx=x-x.mean(0);mu=y.mean(0)
    w=np.linalg.solve(tx.T@tx+np.eye(16),tx.T@(y-mu))
    ab=(w,mu-x.mean(0)@w)
    z=v@w+ab[1]
    return ab,float(np.sqrt(((z-vy)**2).mean(0)).mean())
def call(method,seed,x,y,v,vy,coef):
    n=len(v)
    reserved=(16**2+16*6)*len(x)+2*16**3+12*16**2+n*16*6
    budget=1965775744+n*(1408+1402+1402+1397)
    if method=='direct':
        # Warm numerical dispatch for small systems. Repeat to reduce timer resolution effects.
        times=[]
        for _ in range(31):
            start=time.perf_counter_ns();cpu=time.process_time_ns()
            ab,err=direct(x,y,v,vy)
            times.append([(time.perf_counter_ns()-start)/1e6,(time.process_time_ns()-cpu)/1e6])
        wall,cpu=np.median(times,axis=0)
        return dict(chosen='direct',finalists='D',mac_train=0,mac_eval=0,mac_max=budget,cap=.5,forward=96,wall_ms=wall,cpu_ms=cpu,
            linear_mac=reserved,linear_val=err,validation=err,reps=31),ab,times
    start=time.perf_counter_ns();cpu=time.process_time_ns()
    if method=='mix':
        ab,err=direct(x,y,v,vy)
    rec,net=runner('pair' if method=='mix' else method,seed,x,y,v,vy,coef,reserved=reserved if method=='mix' else 0)
    assert rec['mac_max']==budget
    valid=float(np.nanmin([rec['val'+str(i)] for i in range(4)]))
    rec.update(linear_mac=0,linear_val=np.nan,validation=valid,reps=1)
    if method=='mix':
        rec.update(linear_mac=reserved,linear_val=err,finalists='0|3|D')
        if err<=valid:
            rec.update(chosen='direct',forward=96,validation=err)
            net=ab
    rec.update(cpu_ms=(time.process_time_ns()-cpu)/1e6,wall_ms=(time.perf_counter_ns()-start)/1e6)
    assert rec['mac_train']+rec['mac_eval']+rec['linear_mac']<=budget*rec['cap']
    return rec,net,[]
def run(out):
    out.mkdir(exist_ok=False)
    ds=load(out)
    pools=threadpoolctl.threadpool_info()
    assert pools and all(p['num_threads']==1 for p in pools)
    desc=dict(python=platform.python_version(),cpu=platform.machine(),packages={k:meta.version(k) for k in ['numpy','pandas','scikit-learn','matplotlib','Pillow','threadpoolctl']},blas=[{k:p.get(k) for k in ['internal_api','num_threads','version','architecture']} for p in pools])
    (out/'device.json').write_text(json.dumps(desc,indent=2))
    coef=learn()
    g=np.random.default_rng(481251);a=[g.normal(size=(k,p)) for k,p in [(512,16),(512,6),(128,16),(128,6)]]
    for m in METHODS:call(m,9081,*a,coef)
    selected=[];times=[];decisions=[]
    for j,n in enumerate(names):
        x,y=ds[n]['train'];v,vy=ds[n]['val']
        for i,seed in enumerate(SEEDS):
            r=(i+j)%5
            order=METHODS[r:]+METHODS[:r]
            if i>=5:order=order[::-1]
            for pos,m in enumerate(order):
                rec,net,clock=call(m,seed,x,y,v,vy,coef)
                decisions.append(dict(panel=n,seed=seed,method=m,position=pos,**rec))
                selected.append((n,seed,m,rec['chosen'],net))
                times.extend([[n,seed,k,*pair] for k,pair in enumerate(clock)])
            print(n,seed,'sealed',flush=True)
    pd.DataFrame(decisions).to_csv(out/'decisions.csv',index=False)
    pd.DataFrame(times,columns=['panel','seed','repeat','wall_ms','cpu_ms']).to_csv(out/'direct_clock.csv',index=False)
    # No test evaluation until the complete decision log has been closed.
    grouped=[];scores=[]
    for n in names:
        selected.append((n,0,'mean','mean',None))
    for n,seed,m,choice,net in selected:
        a,b=ds[n]['test']
        t=pd.read_csv(out/(n+'_map.csv'));groups=t[t.part=='test'].group.values
        if choice=='mean':z=np.zeros_like(b)
        elif choice=='direct':z=a@net[0]+net[1]
        else:
            z=np.empty_like(b)
            for mod,cols in net:z[:,cols]=mod.predict(a)
        sq=(z-b)**2
        assert np.isfinite(sq).all()
        scores.append([n,seed,m,len(a),*sq.sum(0)])
        frame=pd.DataFrame(sq,columns=['e'+str(i) for i in range(6)])
        frame['n']=1;frame['group']=groups
        grouped.append(frame.groupby('group').sum().reset_index().assign(panel=n,seed=seed,method=m))
    pd.DataFrame(scores,columns=['panel','seed','method','n']+['e'+str(i) for i in range(6)]).to_csv(out/'scores.csv',index=False)
    pd.concat(grouped,ignore_index=True).to_csv(out/'groups.csv',index=False)
    print('DONE',len(decisions),len(scores))
if __name__=='__main__':run(Path(sys.argv[1]))
