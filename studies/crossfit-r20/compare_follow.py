from pathlib import Path
import sys,pandas as pd
from stress20 import SYN,HIGH,METHODS
NEW=['weakhidden','loudhidden']
root,out=map(Path,sys.argv[1:])
names={'lin':'Linear','energy':'Energy in T4','dense':'One direction per output','pairs':'Pair products','blend':'Two directions per output','sparse':'Two directions in T4 only','noise':'Pure noise','noisy':'Noisy single direction','hetero':'Heteroscedastic single direction','loudblend':'Noisy two directions','loudsparse':'Noisy two directions in T4 only','hidden':'Hidden second direction','image':'Grayscale interpolation'}
methods={'light':'Low-cost only','always':'Always train','r19':'Matched R19','cf':'Cross-fit','exact':'Original R19'}
ds={'iid':'IID','pos80':'Dependence shift','high80':'Dependence and scale shift','external':'Image recheck'}
names.update(loudhidden='Noisy hidden second direction',weakhidden='Weak hidden direction in T4')
methods.update(axis='Directional probe')
frames=[]
for r in pd.read_csv(root/'panels.csv').itertuples():
    p=r.panel;m=r.method
    tag='Reused external image' if p=='image' else 'New mechanisms and seeds' if p in NEW else 'Known mechanisms with new seeds'
    labels='p23/p24/p43/p44/p63/p64' if p=='image' else 'T1/T2/T3/T4/T5/T6'
    src='One image with repeated initializations' if p=='image' else 'Prespecified high-noise panel' if p in HIGH else 'Synthetic'
    a={'sample_group':tag,'task_family':names[p],'evidence':src,'test_condition':ds[r.domain],'policy':methods[m],'mean_wall_ms':r.wall_ms,'launches_of_12':r.launched,'mean_nrmse':r.macro,'output_order':labels}
    for j in range(1,7):a['t%d_nrmse'%j]=getattr(r,'t%d'%j)
    a.update({'worthwhile_matched':r.worth,'hits_matched':r.tp,'false_starts_matched':r.fp,'misses_matched':r.fn,'launched_but_unused':r.unused,'mean_probe_ms':r.probe_ms,'mean_cpu_ms':r.cpu_ms,'median_wall_ms':r.p50_ms,'p90_wall_ms':r.p90_ms,'mean_compute_fraction':r.fraction,'max_compute_fraction':r.cap,'panel':p,'method':m,'domain':r.domain})
    if m=='exact':
        for k in ['hits_matched','false_starts_matched','misses_matched']:a[k]=''
    frames.append(a)
df=pd.DataFrame(frames)
df['order']=df.panel.map({p:i for i,p in enumerate(SYN+['image'])})*100+df.domain.map({k:i for i,k in enumerate(ds)})*10+df.method.map({k:i for i,k in enumerate(['light','r19','cf','axis','always'])})
df.sort_values('order').drop(columns='order').to_csv(out,encoding='utf-8',float_format='%.10g',index=False,mode='x')
