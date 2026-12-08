from common import *

def analyze(d,columns,out):
    bins={};rows=[]
    for model,g in d.groupby('model'):
        tr=g[g.split.eq('train')];v=g[g.split.eq('val')]
        for c in columns:
            values=tr[c].dropna()
            if len(values)==0:cuts=[]
            elif values.nunique()<=5:cuts=[float(x) for x in sorted(values.unique())[:-1]]
            else:cuts=sorted(set(float(x) for x in values.quantile([.25,.5,.75])))
            bins[model+'/'+c]=cuts
            labels=np.searchsorted(cuts,v[c].to_numpy(float),side='left').astype(str)
            labels[v[c].isna().to_numpy()]='missing'
            view=v.assign(bin=labels)
            for benchmark,q in [('ALL',view),*list(view.groupby('benchmark'))]:
                for bucket,h in q.groupby('bin'):
                    rows.append({'model':model,'benchmark':benchmark,'feature':c,'bin':bucket,**paired(h.dp,h.mt,h.source_sha256),**pd.Series(outcome(h)).value_counts().to_dict()})
    dump(out/'training_bins.json',bins)
    pd.DataFrame(rows).to_csv(out/'validation_associations.csv',index=False)
