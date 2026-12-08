import os,sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.tree import DecisionTreeClassifier,export_text
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'router-experiments/linguistic-investigation-20261029'))
from common import data,dump,sha,paired,holm,binomtest
from bnrouter.classifier_sweep import FEATURES
COLS=list(FEATURES)+['s_log_chars'];SIZES=[10,20,40,80,160];DEPTHS=[1,2,3,4];CUTS=[.30,.35,.40,.45,.50,.55,.60,.65,.70]

def decide(pack,g):
 if pack['estimator'] is None:return np.zeros(len(g),bool)
 return pack['estimator'].predict_proba(g[COLS].to_numpy(float))[:,1]>pack['cut']
def select(candidates):
 frontier=[c for c in candidates if not any(o['correct']>=c['correct'] and o['leaves']<=c['leaves'] and (o['correct']>c['correct'] or o['leaves']<c['leaves']) for o in candidates)]
 a=[c['correct'] for c in frontier];s=[c['leaves'] for c in frontier]
 for c in candidates:
  c['pareto']=c in frontier;c['distance']=((max(a)-c['correct'])/max(1,max(a)-min(a)))**2+((c['leaves']-min(s))/max(1,max(s)-min(s)))**2
 return min(frontier,key=lambda c:(c['distance'],c['leaves'],c['depth'],-c['min_leaf'],-(c['cut'] or 1.)))
def main():
 assert os.environ.get('SLURM_JOB_ID');out=HERE/'results';out.mkdir(exist_ok=True)
 if (out/'selected_on_validation.json').exists():raise SystemExit('Already frozen.')
 d=data();selected={};packs={};frames={};candidates_rows=[]
 reference=json.loads((ROOT/'router-experiments/artifact-informed-20261027/results/selected_on_validation.json').read_text())['selected']
 dump(out/'protocol.json',{'leaf_sizes':SIZES,'depths':DEPTHS,'cutoffs':CUTS,'max_leaves':4,'selection':'Same normalized Pareto accuracy/leaf-count objective; deterministic ties fewer leaves, shallower depth, larger min leaf, higher cutoff','arms':['baseline','leaf_size_only','cutoff_only','joint'],'features':COLS,'target':'MTBP correctness where DP/MTBP correctness differs; train only','test_status':'Exploratory reused test; all arms freeze before scoring; no winner chosen from test'})
 for model,g in d.groupby('model'):
  frames[model]=g;tr=g[g.split.eq('train')&g.dp.ne(g.mt)];v=g[g.split.eq('val')];trees={}
  for size in SIZES:
   for depth in DEPTHS:
    t=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=size,random_state=0).fit(tr[COLS].to_numpy(float),tr.mt.astype(int))
    if t.get_n_leaves()<=4:trees[size,depth]=t
  baseline_depth=reference[model]['pareto_tree']['model_signals']['max_depth'];base=trees[20,baseline_depth]
  basepack={'estimator':base,'cut':.5,'min_leaf':20,'depth':baseline_depth,'leaves':base.get_n_leaves()}
  assert np.isclose(100*np.where(decide(basepack,v),v.mt,v.dp).mean(),reference[model]['pareto_tree']['model_signals']['validation_accuracy'])
  for arm in ['baseline','leaf_size_only','cutoff_only','joint']:
   if arm=='baseline':pack=basepack.copy()
   else:
    cs=[]
    for (size,depth),tree in trees.items():
     if arm=='cutoff_only' and size!=20:continue
     for cut in ([.5] if arm=='leaf_size_only' else CUTS):
      p={'estimator':tree,'cut':cut,'min_leaf':size,'depth':depth,'leaves':tree.get_n_leaves()}
      cs.append({k:x for k,x in p.items() if k!='estimator'}|{'correct':int(np.where(decide(p,v),v.mt,v.dp).sum())})
    cs.append({'cut':None,'min_leaf':0,'depth':0,'leaves':1,'correct':int(v.dp.sum())})
    chosen=select(cs);pack={**chosen,'estimator':None if chosen['depth']==0 else trees[chosen['min_leaf'],chosen['depth']]}
    candidates_rows.extend([{'model':model,'arm':arm,**c} for c in cs])
   pack['validation_accuracy']=100*np.where(decide(pack,v),v.mt,v.dp).mean();key=model+'/'+arm;packs[key]=pack;selected[key]={k:x for k,x in pack.items() if k!='estimator'}
   joblib.dump({**pack,'features':COLS},out/(key.replace('/','__')+'.joblib'))
   (out/(key.replace('/','__')+'.txt')).write_text('Always DP' if pack['estimator'] is None else export_text(pack['estimator'],feature_names=COLS,decimals=12))
 dump(out/'selected_on_validation.json',{'selected':selected,'features':COLS});frozen=sha(out/'selected_on_validation.json')
 pd.DataFrame(candidates_rows).to_csv(out/'validation_candidates.csv',index=False)
 predictions=[];rows=[];nodes=[];leaves=[]
 for key,pack in packs.items():
  model,arm=key.split('/');g=frames[model];t=g[g.split.eq('test')];r=decide(pack,t);correct=np.where(r,t.mt,t.dp)
  predictions.append(t[['model','item_key','source_sha256','dp','mt']].assign(arm=arm,route_MTBP=r,correct=correct))
  rows.append({'model':model,'arm':arm,**paired(t.dp,correct,t.source_sha256),'MTBP':100*t.mt.mean(),'MTBP_route':100*r.mean(),'oracle_gain':100*(np.maximum(t.dp,t.mt)-t.dp).mean(),'min_leaf':pack['min_leaf'],'depth':pack['depth'],'leaves':pack['leaves'],'cut':pack['cut'],'validation_accuracy':pack['validation_accuracy']})
  if arm!='joint':continue
  v=g[g.split.eq('val')];tree=pack['estimator'];ids=tree.apply(v[COLS].to_numpy(float)) if tree is not None else np.zeros(len(v),int)
  vr=decide(pack,v);vc=np.where(vr,v.mt,v.dp)
  for node in np.unique(ids):
   ix=ids==node;h=v[ix]
   leaves.append({'model':model,'leaf':node,'route':'MTBP' if vr[ix][0] else 'DP','n':len(h),'DP':100*h.dp.mean(),'MTBP':100*h.mt.mean(),'rescues':int((vc[ix]>h.dp).sum()),'harms':int((vc[ix]<h.dp).sum())})
  if tree is not None:
   for i in range(tree.tree_.node_count):
    j=tree.tree_.feature[i];prob=tree.tree_.value[i,0,1]/tree.tree_.value[i,0].sum()
    nodes.append({'model':model,'node':i,'left':int(tree.tree_.children_left[i]),'right':int(tree.tree_.children_right[i]),'feature':COLS[j] if j>=0 else 'leaf','threshold':float(tree.tree_.threshold[i]),'p_MTBP':prob,'route':'MTBP' if prob>pack['cut'] else 'DP'})
 pred=pd.concat(predictions);pred.to_csv(out/'predictions.csv',index=False);pd.DataFrame(rows).to_csv(out/'results.csv',index=False);pd.DataFrame(nodes).to_csv(out/'joint_nodes.csv',index=False);pd.DataFrame(leaves).to_csv(out/'joint_validation_leaves.csv',index=False)
 comparisons=[]
 for model,g in pred.groupby('model'):
  before=g[g.arm.eq('baseline')].set_index('item_key').sort_index()
  for arm in ['leaf_size_only','cutoff_only','joint']:
   after=g[g.arm.eq(arm)].set_index('item_key').sort_index();assert before.index.equals(after.index)
   q=after.assign(before=before.correct).reset_index().sort_values('item_key').drop_duplicates('source_sha256');diff=q.correct-q.before;h=int((diff>0).sum());bad=int((diff<0).sum())
   stat=paired(before.correct,after.correct,after.source_sha256);stat['p_exact']=float(binomtest(h,h+bad,.5).pvalue) if h+bad else 1.
   stat['test_note']='Exact McNemar on one item/source sensitivity; CI on all items clustered by source'
   comparisons.append({'model':model,'arm':arm,**stat})
 holm(pd.DataFrame(comparisons)).to_csv(out/'paired_controls.csv',index=False)
 assert sha(out/'selected_on_validation.json')==frozen
 dump(out/'manifest.json',{'job_id':os.environ['SLURM_JOB_ID'],'code_sha256':sha(Path(__file__)),'input_sha256':sha(ROOT/'router-experiments/artifact-informed-20261027/results/population_features.csv'),'selection_sha256':frozen,'bootstrap':5000,'primary_comparisons':6})
 (out/'COMPLETE').write_text('All choices frozen before test; bounded control study complete.\n')
if __name__=='__main__':main()
