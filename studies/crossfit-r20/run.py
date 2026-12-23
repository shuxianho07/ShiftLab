import time,json,platform,threadpoolctl,importlib.metadata as md,sys
from pathlib import Path
import numpy as np,pandas as pd
from inputs import SEEDS, ALL, image_data, synth, digest
from gate import run, METHODS, infer2
KEY=['panel','seed','method']
TASKS=['t'+str(i+1) for i in range(6)]
def timed(m,s,tr):
    ts=[]
    for i in range(5):
        a=time.perf_counter_ns();b=time.process_time_ns()
        rec,bank,pick,A,B,trace=run(m,s,tr)
        cpu=(time.process_time_ns()-b)/1e6;wall=(time.perf_counter_ns()-a)/1e6
        ts.append([wall,cpu,rec['probe_ms']])
        if rec['launched']:break
    rec['wall_ms'],rec['cpu_ms'],rec['probe_ms']=np.median(ts,axis=0)
    return rec,bank,pick,A,B,trace,ts
def main(out):
    out.mkdir()
    dev=threadpoolctl.threadpool_info()
    assert dev and all(p['num_threads']==1 for p in dev)
    device=dict(python=platform.python_version(),architecture=platform.machine(),packages={k:md.version(k) for k in ['numpy','pandas','scikit-learn','matplotlib','Pillow','threadpoolctl']},blas=[{k:p.get(k) for k in ['internal_api','architecture','num_threads','version']} for p in dev])
    (out/'device.json').write_text(json.dumps(device,indent=2))
    img=image_data(out)
    tr,_=synth('lin',8211)
    for m in METHODS:run(m,8211,tr)
    jobs=[];d=[];clocks=[];val=[];folds=[];inputs=[];maps=[]
    for i,s in enumerate(SEEDS):
        offset=i%len(ALL)
        for p in ALL[offset:]+ALL[:offset]:
            tr=img[0] if p=='image' else synth(p,s)[0]
            inputs.append([p,s,*[digest(a.tobytes()) for a in [*tr[:4],tr[-1]['fold']]]])
            maps.extend([p,s,j,f] for j,f in enumerate(tr[-1]['fold']))
            r=(i+ALL.index(p))%len(METHODS)
            for pos,m in enumerate(METHODS[r:]+METHODS[:r]):
                rec,bank,pick,A,B,trace,ts=timed(m,s,tr)
                key=[p,s,m]
                d.append(dict(panel=p,seed=s,method=m,pos=pos,reps=len(ts),picks='|'.join(pick),**rec))
                clocks.extend([*key,h,*t] for h,t in enumerate(ts))
                for stage,obj in [('A',A),('B',B)]:
                    for k,a in obj.items():val.append([*key,stage,k,*a])
                if trace is not None:
                    for f,z in enumerate(trace):
                        for j,row in enumerate(z):
                            folds.append([p,s,f,j+1,list(A)[int(row[0])],int(row[1]),*row[2:]])
                jobs.append((p,s,m,bank,pick))
        print('seed',s,'decisions',len(jobs),flush=True)
    def write(k,t,c=None):
        pd.DataFrame(t,columns=c).to_csv(out/(k+'.csv'),index=False)
    write('decisions',d)
    write('clocks',clocks,KEY+['rep','wall_ms','cpu_ms','probe_ms'])
    write('validation',val,KEY+['stage','family']+TASKS)
    write('folds',folds,KEY[:2]+['fold','task','base','n','before','after','pred2','cross'])
    write('inputs',inputs,KEY[:2]+['X','Y','V','T','fold'])
    write('assign',maps,KEY[:2]+['row','fold'])
    files=sorted(out.glob('*.csv'))+sorted(out.glob('*.json'))
    (out/'locked.sha256').write_text(''.join(digest(f.read_bytes())+'  '+f.name+'\n' for f in files))
    print('locked',flush=True)
    sums=[];prior=None;hashes=[]
    for p,s,m,bank,pick in jobs:
        if prior!=(p,s):
            tt=img[1] if p=='image' else synth(p,s)[1]
            for dom,(x,y) in tt.items():hashes.append([p,s,dom,digest(x.tobytes()),digest(y.tobytes())])
            prior=p,s
        for dom,(x,y) in tt.items():
            z=infer2(bank,pick,x)
            sums.append([p,s,m,dom,len(x),*np.sum((z-y)**2,axis=0)])
    write('sums',sums,KEY+['domain','n']+['sse'+str(i+1) for i in range(6)])
    write('tests',hashes,KEY[:2]+['domain','x','y'])
    print('test ledgers',len(sums))
if __name__=='__main__':main(Path(sys.argv[1]))
