import hashlib, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'bn-translation-router/src'))
PARENT=ROOT/'router-experiments/artifact-informed-20261027/results'
BT=ROOT/'router-experiments/backtranslation-artifacts-20261027/results'
INTERP=ROOT/'router-experiments/router-interpretation-20261028'
SEED=20261029

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj): Path(p).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:x.item() if hasattr(x,'item') else str(x))+'\n')
def begin(stage,inputs,result_dir="results"):
    assert os.environ.get('SLURM_JOB_ID'), 'Experiments require a Slurm job.'
    out=HERE/stage/result_dir;out.mkdir(exist_ok=True)
    if (out/'COMPLETE').exists(): raise SystemExit('Already complete; preserve frozen results.')
    dump(out/'manifest.json',{'job_id':os.environ['SLURM_JOB_ID'],'seed':SEED,'inputs':{str(p.relative_to(ROOT)):sha(p) for p in inputs},'code':{str(p.relative_to(HERE)):sha(p) for p in HERE.rglob('*.py')},'status':'running','test_status':'exploratory reused test'})
    return out

def finish(out):
    (out/'COMPLETE').write_text('Completed successfully.\n')
    p=out/'manifest.json';m=json.loads(p.read_text());m['status']='complete';dump(p,m)

def data():
    d=pd.read_csv(PARENT/'population_features.csv')
    for _,g in d.groupby('model'):
        assert not g.duplicated(['item_key']).any()
        s={k:set(v.source_sha256) for k,v in g.groupby('split')}
        assert not s['train']&s['val'] and not s['test']&(s['train']|s['val'])
    return d

def texts():
    t=pd.read_csv(ROOT/'bn-translation-router/runs/v2_population/input.csv',keep_default_na=False)
    assert t.item_key.is_unique
    return t[['item_key','direct_prompt','mt_prompt']]

def outcome(g):
    return np.select([(g.dp==1)&(g.mt==1),(g.dp==0)&(g.mt==0),g.dp>g.mt],['both_correct','both_wrong','DP_only_correct'],default='MTBP_only_correct')

def paired(before,after,groups,repetitions=5000):
    before=np.asarray(before,dtype=int);after=np.asarray(after,dtype=int);delta=after-before
    ids,inv=np.unique(np.asarray(groups).astype(str),return_inverse=True)
    sums=np.bincount(inv,weights=delta);sizes=np.bincount(inv)
    rng=np.random.default_rng(SEED);boot=[]
    for start in range(0,repetitions,100):
        ix=rng.integers(0,len(ids),size=(min(100,repetitions-start),len(ids)))
        boot.extend(100*sums[ix].sum(axis=1)/sizes[ix].sum(axis=1))
    helped=int((delta>0).sum());harmed=int((delta<0).sum())
    p=float(binomtest(helped,helped+harmed,.5).pvalue) if helped+harmed else 1.
    independent=len(ids)==len(delta)
    return {'n':len(delta),'source_groups':len(ids),'baseline':100*before.mean(),'accuracy':100*after.mean(),'gain_pp':100*delta.mean(),'ci_low':float(np.percentile(boot,2.5)),'ci_high':float(np.percentile(boot,97.5)),'rescues':helped,'harms':harmed,'p_exact':p if independent else np.nan,'test_note':'exact McNemar' if independent else 'McNemar withheld: repeated sources; use clustered CI'}

def holm(frame):
    frame=frame.copy();frame['p_holm']=np.nan
    good=frame.p_exact.dropna().sort_values();n=len(good);v=0.
    for j,(idx,p) in enumerate(good.items()):
        v=max(v,min(1.,(n-j)*p));frame.loc[idx,'p_holm']=v
    return frame
