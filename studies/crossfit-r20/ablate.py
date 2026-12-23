"""Offline 2x2. Only cells used by the two preregistered second-stage arms were actually timed."""
import pandas as pd,numpy as np,sys
from pathlib import Path
root=Path(sys.argv[1])
a=pd.read_csv(root/'probe.csv')
s=pd.read_csv(root/'per_seed.csv')
rows=[]
for feature in ['cf','axis']:
    for gate in ['weak','strong']:
        b=a[a.method==feature].groupby(['panel','seed'])[gate].any().to_dict()
        for (p,seed,dom),frame in s.groupby(['panel','seed','domain']):
            t=frame.set_index('method')
            go=t.loc[feature,'screen']>0 or bool(b[p,seed])
            v=t.loc['always' if go else 'light'];worth=int(v.worth)
            if (gate=='weak')==(feature=='cf'):
                assert go==t.loc[feature,'launched']
                np.testing.assert_allclose(v.macro,t.loc[feature,'macro'])
            rows.append(dict(panel=p,seed=seed,domain=dom,probe=feature,threshold=gate,launch=int(go),worth=worth,fp=int(go)*(1-worth),fn=(1-int(go))*worth,macro=v.macro))
r=pd.DataFrame(rows)
r.to_csv(root/'ablation_cases.csv',index=False)
v=[]
for label,panels in dict(all=set(r.panel)-{'image'},high=['noisy','hetero','loudblend','loudsparse'],image=['image'],hidden3=['hidden','loudhidden','weakhidden']).items():
    q=r[r.panel.isin(panels)].groupby(['domain','probe','threshold'])
    v.append(pd.concat([q[['launch','fp','fn','worth']].sum(),q.macro.mean()],axis=1).reset_index().assign(scope=label))
pd.concat(v).to_csv(root/'ablation.csv',index=False)
