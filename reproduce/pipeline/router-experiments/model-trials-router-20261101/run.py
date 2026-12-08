import os,sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.ensemble import RandomForestClassifier
H=Path(__file__).resolve().parent;R=H.parents[1];O=H/'results';O.mkdir(exist_ok=True)
sys.path.insert(0,str(R/'bn-translation-router/src'))
sys.path.insert(0,str(R/'router-experiments/linguistic-investigation-20261029'))
sys.path.insert(0,str(R/'thesis-statistics'))
from common import dump,sha
from paired_statistics import paired,holm
from bnrouter.config import outcome_files
from bnrouter.research import load_population,add_structure

def route(b,g):
 p=b['model'].predict_proba(g[b['features']].to_numpy(float))[:,1]
 return (p>b['cut']) & (g.agree.eq(0).to_numpy() if b['method']=='random_forest' else True)
def main():
 assert os.environ.get('SLURM_JOB_ID');assert not (O/'selected_on_validation.json').exists()
 import audit
 W,items,inputs=load_population('v1');d=add_structure(W,items,O,'v1');coverage=[];rq1=[]
 for model in ['gemma4-12b','qwen3-8b']:
  for bench in ['belebele','bluck','bennumeval','bnmmlu']:
   path=outcome_files(bench)[model];paths=list(path.glob('*_results.csv')) if path.is_dir() else [path];inputs+=paths
   q=pd.concat([pd.read_csv(p,keep_default_na=False) for p in paths]);q['item_key']=bench+':'+q.sample_id.astype(str)
   valid=q.translation_error.eq('')&q.translated_prompt_en.ne('')&q.gold_answer.astype(str).str.upper().isin(list('ABCD'))
   if 'evaluation_valid' in q:valid &= q.evaluation_valid.astype(str).str.lower().eq('true')
   v=q[valid];keys=set(items.item_key)&set(v.item_key)
   matched=items.set_index('item_key').loc[sorted(keys)];vv=v.set_index('item_key').loc[sorted(keys)]
   assert matched.mt_prompt.equals(vv.translated_prompt_en.rename('mt_prompt'))
   sourcecol='mcq_prompt_bn' if 'mcq_prompt_bn' in v else 'direct_prompt_bn'
   before=v.direct_correct.astype(str).str.lower().eq('true');after=v.sarvam_correct.astype(str).str.lower().eq('true')
   rq1.append({'model':model,'benchmark':bench,'n':len(v),'DP':100*before.mean(),'MTBP':100*after.mean(),'MTBP-DP':100*(after.astype(int)-before.astype(int)).mean(),'Oracle gain':100*(~before&after).mean()})
   coverage.append({'model':model,'benchmark':bench,'trial_rows':len(q),'valid_letter_items':len(v),'existing_scored_items':len(keys),'valid_unscored_items':len(set(v.item_key)-keys)})
 pd.DataFrame(coverage).to_csv(O/'coverage.csv',index=False);pd.DataFrame(rq1).to_csv(O/'trial_baselines.csv',index=False)
 current=pd.read_csv(R/'router-experiments/artifact-informed-20261027/results/population_features.csv')
 d=d.drop(columns='split').merge(current[['model','item_key','split']],on=['model','item_key'],validate='one_to_one')
 conflict=d.groupby(['model','source_sha256']).split.transform('nunique').gt(1)
 dump(O/'split_audit.json',{'shared_rows':len(d),'conflicting_source_rows_removed':int(conflict.sum())});d=d[~conflict].copy();d.to_csv(O/'population_features.csv',index=False)
 dump(O/'protocol.json',{'data':'Existing validated model-trials translations; exact-prompt matching legacy population_mcq confidence scores','split':'Current item split; remove source groups crossing splits','families':'Current reference tree depth/minleaf20; random forest300/minleaf60','target':'MTBP correctness among training DP/MTBP correctness disagreements','arms':'Frozen raw-trained reference versus validated-data retraining','selection':'Cutoff 0–1 step .1 plus original; max validation accuracy, closest original cutoff tie; retraining selected only with >=3 additional validation correct','evaluation':'Freeze all choices before test; paired comparisons on identical items; source bootstrap5000; exact source sensitivity, Holm8','limits':'Reused test exploratory; validated is pipeline validation not independent semantic certification; RQ1 generated-answer outcomes differ from router letter-score outcomes'})
 packs={};selected={}
 for model,g in d.groupby('model'):
  tr=g[g.split.eq('train')&g.dp.ne(g.mt)];v=g[g.split.eq('val')]
  assert tr.mt.nunique()==2 and len(v)>100
  for method in ['pareto_tree','random_forest']:
   ref=joblib.load(R/'router-experiments/router-interpretation-20261028/results'/f'{model}_{method}_model_signals.joblib');ref['method']=method
   est=DecisionTreeClassifier(max_depth=ref['model'].max_depth,min_samples_leaf=20,random_state=0) if method=='pareto_tree' else RandomForestClassifier(n_estimators=300,min_samples_leaf=60,random_state=0,n_jobs=4)
   est.fit(tr[ref['features']].to_numpy(float),tr.mt.astype(int));new={**ref,'model':est};scores=[]
   for cut in sorted(set([ref['cut']]+[i/10 for i in range(11)])):
    new['cut']=cut;scores.append((int(np.where(route(new,v),v.mt,v.dp).sum()),cut))
   score,cut=min(scores,key=lambda s:(-s[0],abs(s[1]-ref['cut']),-s[1]));new['cut']=cut;base=int(np.where(route(ref,v),v.mt,v.dp).sum());key=model+'/'+method
   packs[key]={'Frozen reference':ref,'Retrained on validated data':new}
   selected[key]={'cut':cut,'validation_n':len(v),'reference_correct':base,'retrained_correct':score,'selected':'Retrained on validated data' if score-base>=3 else 'Frozen reference'}
   joblib.dump(new,O/(key.replace('/','__')+'.joblib'))
   if method=='pareto_tree':(O/(model+'_tree.txt')).write_text(export_text(est,feature_names=ref['features'],decimals=12))
 dump(O/'selected_on_validation.json',selected);freeze=sha(O/'selected_on_validation.json');rows=[];comp=[];preds=[];sub=[]
 for key,pack in packs.items():
  model,method=key.split('/');t=d[d.model.eq(model)&d.split.eq('test')];corrects={}
  for arm,b in pack.items():
   r=route(b,t);c=np.where(r,t.mt,t.dp);corrects[arm]=c
   rows.append({'model':model,'router':method,'arm':arm,'MTBP':100*t.mt.mean(),'Oracle gain':100*(np.maximum(t.dp,t.mt)-t.dp).mean(),'MTBP_route':100*r.mean(),**paired(t.dp,c,t.source_sha256,t.item_key)})
   preds.append(t[['model','item_key','source_sha256','benchmark','dp','mt']].assign(router=method,arm=arm,route_MTBP=r,correct=c))
   for benchmark,q in t.groupby('benchmark'):
    mask=t.index.isin(q.index);sub.append({'model':model,'router':method,'arm':arm,'benchmark':benchmark,'MTBP':100*q.mt.mean(),**paired(q.dp,c[mask],q.source_sha256,q.item_key)})
  comp.append({'model':model,'router':method,'comparison':'Retrained vs frozen',**paired(corrects['Frozen reference'],corrects['Retrained on validated data'],t.source_sha256,t.item_key)})
  comp.append({'model':model,'router':method,'comparison':'Validation-selected vs DP',**paired(t.dp,corrects[selected[key]['selected']],t.source_sha256,t.item_key)})
 pd.DataFrame(rows).to_csv(O/'results.csv',index=False);holm(pd.DataFrame(comp)).to_csv(O/'comparisons.csv',index=False);pd.concat(preds).to_csv(O/'predictions.csv',index=False);pd.DataFrame(sub).to_csv(O/'benchmark_results.csv',index=False)
 assert sha(O/'selected_on_validation.json')==freeze
 dump(O/'manifest.json',{'job_id':os.environ['SLURM_JOB_ID'],'code_sha256':sha(Path(__file__)),'inputs':{str(p.relative_to(R)):sha(p) for p in inputs},'selection_sha256':freeze});(O/'COMPLETE').write_text('Validated model-trials router comparison completed.\n');print(pd.DataFrame(coverage).to_string(index=False));print(pd.DataFrame(rows)[['model','router','arm','n','before','MTBP','after','gain']].to_string(index=False))
if __name__=='__main__':main()
