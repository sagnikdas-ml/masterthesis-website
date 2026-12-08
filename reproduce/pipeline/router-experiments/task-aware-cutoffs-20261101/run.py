import os,sys,json,re
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
H=Path(__file__).resolve().parent;R=H.parents[1];O=H/'results'
sys.path.insert(0,str(R/'router-experiments/linguistic-investigation-20261029'))
from common import data,sha,dump,texts
sys.path.insert(0,str(R/'thesis-statistics'))
from paired_statistics import paired,holm

def category(g):
 return np.select([g.lexical_task.astype(bool),g.s_numbers.gt(0)|g.s_math.gt(0)|g.s_equations.gt(0)],['Bengali language task','Numbers or mathematics'],default='Other questions')
def route(p,c,g,method):
 a=p>c
 return a & g.agree.eq(0).to_numpy() if method=='random_forest' else a

def main():
 assert os.environ.get('SLURM_JOB_ID');O.mkdir(exist_ok=True)
 assert not (O/'selected_on_validation.json').exists(),'Preserve frozen results'
 dump(O/'protocol.json',{'hypothesis':'Question-type-specific switching may improve use of MTBP; annotation defects do not justify universal DP vetoes','groups':'Source-stem language lexicon including word-meaning and one-word-expression markers first, then number/math/equation presence, then other','families':['pareto_tree','random_forest'],'arms':['reference','global_cutoff','task_cutoffs'],'grid':[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1],'minimum_validation_sources_per_group':100,'minimum_validation_net_correct_improvement':3,'tie_break':'closest to reference cutoff, then higher cutoff','human_labels':'Not used as training or validation targets; prior review informs hypothesis only','test':'Previously inspected, exploratory; all configurations frozen before evaluation','primary_comparisons':12})
 d=data()
 tx=texts();stem=tx.direct_prompt.str.split(r'(?m)^\s*A[.)]\s*',n=1,regex=True).str[0]
 tx['lexical_task']=stem.str.contains(r'বানান|উচ্চারণ|সমার্থ|বিপরীতার্থ|বাগধারা|সন্ধি|সমাস|প্রত্যয়|ব্যাকরণ|ধ্বনি|বর্ণ|শব্দ.{0,25}অর্থ|এক\s*কথা|এককথা',regex=True)
 d=d.merge(tx[['item_key','lexical_task']],on='item_key',validate='many_to_one')
 bundles={};chosen={};cand=[];valrows=[]
 for model,g in d.groupby('model'):
  v=g[g.split.eq('val')].copy();v['task']=category(v)
  for method in ['pareto_tree','random_forest']:
   path=R/'router-experiments/router-interpretation-20261028/results'/f'{model}_{method}_model_signals.joblib'
   b=joblib.load(path);ref=b['cut'];assert ref is not None
   pv=b['model'].predict_proba(v[b['features']].to_numpy(float))[:,1]
   reference=np.where(route(pv,ref,v,method),v.mt,v.dp)
   def choose(mask,label):
    q=v[mask];pr=pv[mask];base=int(reference[mask].sum());choices=[]
    for c in sorted(set([ref]+[i/10 for i in range(11)])):
     score=int(np.where(route(pr,c,q,method),q.mt,q.dp).sum())
     choices.append((score,c));cand.append({'model':model,'router':method,'task':label,'cut':c,'correct':score,'n':len(q),'reference_correct':base})
    score,cut=min(choices,key=lambda x:(-x[0],abs(x[1]-ref),-x[1]))
    return cut if q.source_sha256.nunique()>=100 and score-base>=3 else ref
   globalcut=choose(np.ones(len(v),bool),'ALL')
   cuts={k:choose(v.task.eq(k).to_numpy(),k) for k in sorted(v.task.unique())}
   key=model+'/'+method;chosen[key]={'reference':ref,'global_cutoff':globalcut,'task_cutoffs':cuts};bundles[key]=(b,path)
   for arm,c in [('reference',ref),('global_cutoff',globalcut),('task_cutoffs',v.task.map(cuts).to_numpy())]:
    correct=np.where(route(pv,c,v,method),v.mt,v.dp)
    valrows.append({'model':model,'router':method,'arm':arm,'n':len(v),'accuracy':100*correct.mean(),'gain_vs_reference':100*(correct-reference).mean()})
 dump(O/'selected_on_validation.json',chosen);frozen=sha(O/'selected_on_validation.json')
 pd.DataFrame(cand).to_csv(O/'validation_candidates.csv',index=False);pd.DataFrame(valrows).to_csv(O/'validation_results.csv',index=False)
 rows=[];comparisons=[];preds=[];groups=[]
 saved=pd.read_csv(R/'router-experiments/artifact-informed-20261027/results/predictions.csv')
 for key,(b,path) in bundles.items():
  model,method=key.split('/');t=d[d.model.eq(model)&d.split.eq('test')].copy();t['task']=category(t)
  prob=b['model'].predict_proba(t[b['features']].to_numpy(float))[:,1];config=chosen[key];outcomes={}
  for arm in ['reference','global_cutoff','task_cutoffs']:
   c=t.task.map(config[arm]).to_numpy() if arm=='task_cutoffs' else config[arm]
   r=route(prob,c,t,method);correct=np.where(r,t.mt,t.dp);outcomes[arm]=correct
   if arm=='reference':
    old=saved[saved.model.eq(model)&saved.method.eq(method)&saved.features.eq('model_signals')].set_index('item_key').loc[t.item_key]
    assert np.array_equal(correct,old.correct.to_numpy()),'Reference mismatch'
   rows.append({'model':model,'router':method,'arm':arm,'MTBP':100*t.mt.mean(),'MTBP_route':100*r.mean(),**paired(t.dp,correct,t.source_sha256,t.item_key)})
   preds.append(t[['model','item_key','source_sha256','task','benchmark','dp','mt']].assign(router=method,arm=arm,route_MTBP=r,correct=correct))
   for field in ['task','benchmark']:
    for label,q in t.groupby(field):
     mask=t.index.isin(q.index);groups.append({'model':model,'router':method,'arm':arm,'grouping':field,'group':label,'n':len(q),'DP':100*q.dp.mean(),'MTBP':100*q.mt.mean(),'router_accuracy':100*correct[mask].mean(),'rescues':int((correct[mask]>q.dp).sum()),'harms':int((correct[mask]<q.dp).sum())})
  for before,after in [('reference','global_cutoff'),('reference','task_cutoffs'),('global_cutoff','task_cutoffs')]:
   comparisons.append({'model':model,'router':method,'before_arm':before,'after_arm':after,**paired(outcomes[before],outcomes[after],t.source_sha256,t.item_key)})
 pd.DataFrame(rows).to_csv(O/'results.csv',index=False);holm(pd.DataFrame(comparisons)).to_csv(O/'comparisons.csv',index=False);pd.concat(preds).to_csv(O/'predictions.csv',index=False);pd.DataFrame(groups).to_csv(O/'subgroups.csv',index=False)
 assert sha(O/'selected_on_validation.json')==frozen
 dump(O/'manifest.json',{'job_id':os.environ['SLURM_JOB_ID'],'code_sha256':sha(Path(__file__)),'text_sha256':sha(R/'bn-translation-router/runs/v2_population/input.csv'),'population_sha256':sha(R/'router-experiments/artifact-informed-20261027/results/population_features.csv'),'frozen_selection_sha256':frozen,'models':{k:sha(p) for k,(b,p) in bundles.items()}})
 (O/'COMPLETE').write_text('Completed: frozen validation selection; exploratory test.\n')
 print(pd.DataFrame(valrows).to_string(index=False));print(pd.DataFrame(comparisons)[['model','router','before_arm','after_arm','gain','lo','hi']].to_string(index=False))
if __name__=='__main__':main()
