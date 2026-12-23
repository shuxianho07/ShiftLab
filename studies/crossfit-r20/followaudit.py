"""Rebuild decisions from validation ledgers. Never fit the neural network here."""
import sys,hashlib
from pathlib import Path
import pandas as pd,numpy as np
from stress20 import SEEDS,ALL,SYN,HIGH,METHODS
T=['t%d'%i for i in range(1,7)]
K=['panel','seed','method']
def read(k):return pd.read_csv(root/(k+'.csv'),float_precision='round_trip')
def save(k,t):pd.DataFrame(t).to_csv(out/(k+'.csv'),index=False,float_format='%.12g')
root,out=map(Path,sys.argv[1:3]);out.mkdir()
for x in (root/'locked.sha256').read_text().splitlines():
    h,f=x.split('  ');assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
d=read('decisions');c=read('clocks');v=read('validation');f=read('folds');m=read('image_map')
assert len(d)==len(ALL)*len(SEEDS)*5 and set(d.seed)==set(SEEDS) and set(d.panel)==set(ALL) and set(d.method)==set(METHODS)
assert not d.duplicated(K).any() and not v.duplicated(K+['stage','family']).any()
assert not c.duplicated(K+['rep']).any() and c[['wall_ms','cpu_ms']].min().min()>0
pd.testing.assert_series_equal(c.groupby(K).size(),d.set_index(K).sort_index().reps,check_names=False)
for a in ['cpu_ms','wall_ms','probe_ms']:np.testing.assert_allclose(c.groupby(K)[a].median(),d.set_index(K).sort_index()[a])
for label in ['key','region']:assert m.loc[m.part>=-1].groupby(label).part.nunique().max()==1
u=read('assign');assert u.groupby(K[:2]).fold.nunique().eq(4).all() and not u.duplicated(K[:2]+['row']).any()
assert not f.duplicated(K+['fold','task']).any()
np.testing.assert_allclose(f.before+f.pred2-2*f.cross,f.after,atol=1e-10)
a=f.assign(win=(f.before>f.after).astype(int)).groupby(['panel','seed','method','task'])[['n','before','after','win']].sum().reset_index()
a['gain']=np.sqrt(a.before/a.n)-np.sqrt(a.after/a.n)
a['r2']=1-a.after/a.before
a['pass_oof']=(a.gain>=.005)&(a.r2>=.025)&(a.win>=3)
a['weak']=a.pass_oof
a['strong']=(a.gain>=np.maximum(.02,.05*np.sqrt(a.before/a.n)))&(a.win>=3)
a['pass_oof']=np.where(a.method=='cf',a.weak,a.strong)
save('probe',a)
probe={(p,s,l):sum(1<<(int(x.task)-1) for x in g.itertuples() if x.pass_oof) for (p,s,l),g in a.groupby(K)}
assert len(f)==24*len(probe)
scores={}
for x in v.itertuples():
    scores.setdefault((x.panel,x.seed,x.method,x.stage),{})[x.family]=np.array(x[-6:])
for x in d.itertuples():
    p,s,l=x.panel,x.seed,x.method;A=scores[p,s,l,'A'];B=scores[p,s,l,'B'];n=x.n;nv=x.a+x.b
    opts=['lin','mean','sq']+(['near'] if p=='image' else [])+['rf','curve']
    assert n==(2880 if p=='image' else 2048) and x.a==x.b==(600 if p=='image' else 512)
    def test(k,j):
        ref=min(A[t][j] for t in opts if t!=k)
        return ref-A[k][j]>=max(.02,.05*ref)
    rf=sum(1<<j for j in range(6) if test('rf',j))
    curve=sum(1<<j for j in range(6) if test('curve',j) and A['curve'][j]>=.20)
    use=l in ['cf','axis'] and not rf
    assert x.screen==rf and x.extra==curve and x.probe_mask==(probe[p,s,l] if use else -1)
    assert (x.probe_ms>0)==use
    go=(l=='always') or (l in ['r19','exact'] and rf+curve>0) or (l in ['cf','axis'] and (rf>0 or probe[p,s,l]>0))
    assert x.launched==x.finished==go and x.reps==(1 if go else 5)
    assert set(A)==set(B)==set(opts+(['net'] if go else []))
    for stage,values in [('A',A),('B',B)]:
        for k,w in values.items():
            if k=='net' and l=='exact':continue
            np.testing.assert_allclose(scores[p,s,'always',stage][k],w,atol=1e-12,rtol=1e-10)
    cost=sum(n*b*(b+6)+2*b**2*(b+6)+nv*6*b for b in (16,32,80))+(n+nv)*1040+12*nv*(p=='image')
    cost+=n*96+6*(n*306+2*17**3+2*17**2+17*nv)+102*(n+nv)
    reserve=4*(2*72**3+12*72**2)+x.a*(3*72*78+56*72)
    full=1965775744+nv*5609;assert full==x.full_mac
    steps=min(1200,(full//4-cost-(0 if l=='exact' else reserve)-1408*nv)//409600)
    assert steps==x.max_step and x.steps==steps*int(go)
    assert cost+reserve*use+go*(steps*409600+1408*nv)==x.mac<=full//4
    for j,selected in enumerate(x.picks.split('|')):
        def accept(k,o):return A[o][j]-A[k][j]>=max(.02,.05*A[o][j]) and B[o][j]-B[k][j]>=.01
        low=min([t for t in opts if t=='lin' or accept(t,'lin')],key=lambda k:B[k][j])
        assert selected==('net' if go and accept('net',low) else low)
    assert x.net_used==x.picks.split('|').count('net')
s=read('sums');ycols=['sse%d'%i for i in range(1,7)]
assert len(s)==(len(SYN)*3+1)*len(SEEDS)*5 and not s.duplicated(K+['domain']).any()
assert np.isfinite(s[ycols].values).all() and s[ycols].min().min()>=0
assert (s.n==np.where(s.panel=='image',4800,2048)).all()
s[T]=np.sqrt(s[ycols].values/s.n.values[:,None]);s['macro']=s[T].mean(1)
s=s.drop(columns=ycols).merge(d.drop(columns='n'),on=K,validate='many_to_one')
g=['panel','seed','domain'];s['fraction']=s.mac/s.full_mac
def by(arm):return s[s.method==arm].set_index(g).sort_index()
dif=by('always')[T]-by('light')[T]
for arm in ['cf','r19','axis']:
    z=by(arm);np.testing.assert_allclose(z[T],np.where(z.launched.to_numpy()[:,None],by('always')[T],by('light')[T]),atol=1e-12)
np.testing.assert_array_equal(by('axis').screen,by('cf').screen)
mean=dif.mean(1)
a=pd.DataFrame(dict(worth=(((mean<=-.01)|(dif.min(1)<=-.05))&(mean<=.01)&(dif.max(1)<=.05)).astype(int),delta=mean,worst=dif.max(1),best=dif.min(1),best_task=dif.idxmin(axis=1)))
s=s.merge(a.reset_index(),on=g,validate='many_to_one')
s['tp']=s.launched*s.worth;s['fp']=s.launched*(1-s.worth);s['fn']=(1-s.launched)*s.worth;s['tn']=(1-s.launched)*(1-s.worth)
s['unused']=s.launched*(s.net_used==0);s['adopt']=(s.net_used>0).astype(int)
s['ms_wasted']=s.fp*s.wall_ms
save('per_seed',s)
def agg(q,labels):
    group=q.groupby(labels)
    totals=group[['launched','tp','fp','fn','tn','worth','unused','adopt','ms_wasted']].sum()
    av=group[['wall_ms','cpu_ms','probe_ms','fraction','macro']+T].mean()
    return pd.concat([group.size().rename('cases'),totals,av,group.wall_ms.median().rename('p50_ms'),group.wall_ms.quantile(.9).rename('p90_ms'),group.fraction.max().rename('cap')],axis=1).reset_index()
save('panels',agg(s,['panel','domain','method']))
sets={'all':SYN,'high':HIGH,'hidden3':['hidden','loudhidden','weakhidden'],'new':SYN[8:],'image':['image'],'loud_single':['noisy','hetero'],'loud_multi':['loudblend','loudsparse']}
groups=[];boot=[]
idx=np.random.default_rng(20261222).integers(0,len(SEEDS),size=(5000,len(SEEDS)))
for name,panels in sets.items():
    q=s[s.panel.isin(panels)]
    groups.append(agg(q,['domain','method']).assign(scope=name))
    if name=='image':continue
    for domain,z in q.groupby('domain'):
        for method in ['cf','r19','always','light']:
            for k in ['wall_ms','macro','fp','fn','launched','unused']+T:
                if method=='exact' and k in ['fp','fn']:continue
                b=z.groupby(['seed','method'])[k].mean().unstack()
                x=(b['axis']-b[method]).values
                lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5])
                boot.append([name,domain,method,k,x.mean(),lo,hi])
save('scopes',pd.concat(groups))
save('paired',pd.DataFrame(boot,columns=['scope','domain','vs','metric','axis_minus_other','lo025','hi975']))
print('PASS',len(d),'decisions',len(c),'clocks',len(f),'fold-task rows',len(s),'test ledger rows')
