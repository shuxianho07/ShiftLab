"""Reconstruct every OOF coefficient via augmented least squares (no gate code or net training)."""
from pathlib import Path
import sys,tempfile
import pandas as pd,numpy as np
from inputs import image_data,synth,digest
from residual import fit, predict, calibrate, calibrated
root,out=map(Path,sys.argv[1:]);out.mkdir()
def read(k):return pd.read_csv(root/(k+'.csv'),float_precision='round_trip')
f=read('folds').set_index(['panel','seed','fold','task']).sort_index()
d=read('decisions');q=read('inputs');u=read('tests').set_index(['panel','seed','domain'])
v=read('assign').set_index(['panel','seed','row']).sort_index()
with tempfile.TemporaryDirectory(dir=out) as tmp:
    img=image_data(Path(tmp))
    for name in ['image_sources.json','image_map.csv']:assert (Path(tmp)/name).read_bytes()==(root/name).read_bytes()
mx=0;cnt=0;rows=[]
for row in q.itertuples():
    p,s=row.panel,row.seed
    tr,tt=img if p=='image' else synth(p,s)
    X,Y,V,T,meta=tr
    assert tuple(digest(x.tobytes()) for x in (*tr[:4],meta['fold']))==row[-5:]
    for dom,(x,y) in tt.items():
        assert list(u.loc[(p,s,dom)])==[digest(x.tobytes()),digest(y.tobytes())]
    fold=v.loc[(p,s),'fold'].to_numpy()
    np.testing.assert_array_equal(meta['fold'],fold)
    ref=d[(d.panel==p)&(d.seed==s)&(d.method=='cf')].iloc[0]
    if ref.screen>0:continue
    V=V[:meta['A']];T=T[:meta['A']]
    lin=fit(X,Y,'lin');proj=predict('lin',lin,X)
    z=(predict('lin',lin,V)-proj.mean(0))/np.maximum(proj.std(0),1e-8)
    pred=dict(lin=predict('lin',lin,V),mean=np.zeros_like(T),sq=predict('sq',fit(X,Y,'sq'),V))
    if p=='image':pred.update(near=predict('near',meta,V))
    pred.update(rf=predict('rf',fit(X,Y,'rf'),V),curve=calibrated(calibrate(lin,X,Y),V))
    # Column order of the pair features deliberately differs from the screening implementation.
    D=np.column_stack([z,np.tanh(2*z)]+[np.tanh(2*(z[:,i]+a*z[:,j])) for i in range(6) for j in range(6) if i!=j for a in [-.6,.6]])
    for k in range(4):
        keep=fold!=k;test=~keep;n=sum(keep)
        best=[min(pred,key=lambda m:np.linalg.norm((T-pred[m])[keep,j])) for j in range(6)]
        R=T-np.column_stack([pred[b][:,j] for j,b in enumerate(best)])
        W=(D-D[keep].mean(0))/np.maximum(D[keep].std(0),1e-8)
        W=np.column_stack([np.ones(len(W)),W])
        ext=np.sqrt(.05*n)*np.eye(73)[1:]
        B=np.linalg.lstsq(np.vstack([W[keep],ext]),np.vstack([R[keep],np.zeros((72,6))]),rcond=None)[0]
        P=W[test]@B;A=R[test]
        a=f.loc[(p,s,k)].sort_index()
        assert a.base.tolist()==best and a.n.eq(len(A)).all()
        stats=np.column_stack([(A*A).sum(0),((A-P)**2).sum(0),(P*P).sum(0),(P*A).sum(0)])
        b=a[['before','after','pred2','cross']].values
        np.testing.assert_allclose(stats,b,atol=2e-9,rtol=1e-10)
        err=abs(stats-b).max();mx=max(mx,err);cnt+=6;rows.append([p,s,k,len(A),err])
assert cnt==len(f)
pd.DataFrame(rows,columns=['panel','seed','fold','n','max_abs_diff']).to_csv(out/'recomputed.csv',index=False)
print('PASS',len(q),'input cases',len(u),'test hashes',cnt,'fold tasks; maximum absolute stats deviation',mx)
