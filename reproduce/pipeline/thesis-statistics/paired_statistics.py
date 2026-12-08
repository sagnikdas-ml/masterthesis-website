import numpy as np
import pandas as pd
from scipy.stats import binomtest

def paired(before,after,groups,keys):
 q=pd.DataFrame({'before':np.asarray(before,int),'after':np.asarray(after,int),'group':np.asarray(groups).astype(str),'key':np.asarray(keys).astype(str)})
 q['delta']=q.after-q.before;agg=q.groupby('group').delta.agg(['sum','size']).to_numpy()
 patterns,counts=np.unique(agg,axis=0,return_counts=True);rng=np.random.default_rng(20261101)
 draws=rng.multinomial(len(agg),counts/counts.sum(),size=5000)
 boot=100*(draws@patterns[:,0])/(draws@patterns[:,1]);u=q.sort_values('key').drop_duplicates('group');h=int((u.delta>0).sum());b=int((u.delta<0).sum())
 return {'n':len(q),'unique_n':len(u),'before':100*q.before.mean(),'after':100*q.after.mean(),'gain':100*q.delta.mean(),'lo':float(np.percentile(boot,2.5)),'hi':float(np.percentile(boot,97.5)),'rescues':int((q.delta>0).sum()),'harms':int((q.delta<0).sum()),'p':float(binomtest(h,h+b,.5).pvalue) if h+b else 1.}
def holm(d):
 d=d.copy();d['p_holm']=np.nan;v=0.;valid=d.p.dropna().sort_values()
 for i,(idx,p) in enumerate(valid.items()):v=max(v,min(1.,p*(len(valid)-i)));d.loc[idx,'p_holm']=v
 return d
