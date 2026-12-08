import importlib.util,json,os,sys
from pathlib import Path
from datetime import datetime,timezone
import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'results'
OPT=ROOT/'router-experiments/prompt-feature-optimization-20261105'
sys.path.insert(0,str(OPT))
spec=importlib.util.spec_from_file_location('ablation_util',OPT/'run.py');U=importlib.util.module_from_spec(spec);spec.loader.exec_module(U)

COMPARISONS=[('bn_base','bn_task','Add new task features'),('bn_base','bn_structure','Add corrected structure features'),('bn_base','bn_full','Add all new BN features'),('bn_structure','bn_full','Task features on top of structure'),('bn_task','bn_full','Structure on top of task'),('bn_full','bn_en_legacy','Add existing EN/pair features'),('bn_full','bn_en_corrected','Add corrected EN/pair features'),('bn_full','bn_en_full','BN+EN versus BN only (main input ablation)'),('bn_en_legacy','bn_en_full','Add corrected EN features to existing EN features'),('bn_en_corrected','bn_en_full','Add existing EN features to corrected EN features')]
PARAMETERS={'decision_tree':dict(max_depth=3,min_samples_leaf=20,random_state=0),'random_forest':dict(n_estimators=300,min_samples_leaf=60,max_features='sqrt',random_state=0,n_jobs=4)}

def route(pack,frame):
    est=pack['estimator'];x=frame[pack['features']]
    if pack['method']=='decision_tree':return est.predict(x)==1
    return est.predict_proba(x)[:,list(est.classes_).index(1)]>.5

def main():
    if not os.environ.get('SLURM_JOB_ID'):raise SystemExit('Use Slurm for fitting.')
    OUT.mkdir(exist_ok=False)
    inputs=[ROOT/'router-experiments/artifact-informed-20261027/results/population_features.csv',ROOT/'router-experiments/linguistic-investigation-20261029/02_prompt_complexity/results_v2/source_features.csv',ROOT/'router-experiments/human-feature-router-20261105/results/review_features.csv',OPT/'results/new_features.csv']
    assert (OPT/'results/COMPLETE').exists()
    d=pd.read_csv(inputs[0])
    for p in inputs[1:]:d=d.merge(pd.read_csv(p),on='item_key',validate='many_to_one')
    base=[c for c in d if c.startswith(('s_','c_'))]
    task=[c for c in d if c.startswith('z_task_') or c in ['z_language_short_options','z_passage_log_words','z_numeric_options_math']]
    structure=[c for c in d if c.startswith('z_') and c not in task]
    legacy=[c for c in d if c.startswith(('x_','a_','h_')) and c!='a_content_loss_probability' and not c.endswith('_train_residual')]
    corrected=[c for c in d if c.startswith('p_')]
    full=base+task+structure
    arms=dict(bn_base=base,bn_task=base+task,bn_structure=base+structure,bn_full=full,bn_en_legacy=full+legacy,bn_en_corrected=full+corrected,bn_en_full=full+legacy+corrected)
    assert len(set(full))==len(full) and not set(task)&set(structure)
    assert all(c.startswith(('s_','c_','z_')) for c in full)
    assert set(arms['bn_en_full'])-set(full)==set(legacy+corrected)
    assert np.isfinite(d[arms['bn_en_full']].to_numpy(float)).all()
    U.dump(OUT/'manifest.json',dict(job_id=os.environ['SLURM_JOB_ID'],inputs={str(p.relative_to(ROOT)):U.sha(p) for p in inputs},code={str(p.relative_to(ROOT)):U.sha(p) for p in [HERE/'run.py',HERE/'protocol.txt',OPT/'features_v2.py',OPT/'run.py']},parameters=PARAMETERS,cutoff=.5,agreement_guard=False,feature_sets=arms,feature_groups=dict(base=base,new_task=task,new_structure=structure,legacy_pair=legacy,corrected_pair=corrected),comparisons=COMPARISONS,test_status='Exploratory reused test, fixed settings, no tuning or fallback between arms'))
    fitted={};validation=[];audit=[]
    for model,g in d.groupby('model'):
        sets={s:set(g.loc[g.split.eq(s),'source_sha256']) for s in ['train','val','test']}
        assert g.item_key.is_unique and g.source_sha256.notna().all()
        assert not sets['train']&sets['val'] and not sets['test']&(sets['train']|sets['val'])
        for s in sets:audit.append(dict(model=model,split=s,n=int(g.split.eq(s).sum()),sources=len(sets[s])))
        tr=g[g.split.eq('train')&g.dp.ne(g.mt)];v=g[g.split.eq('val')]
        for method,params in PARAMETERS.items():
            for arm,cols in arms.items():
                print('Fitting',model,method,arm,flush=True)
                est=(DecisionTreeClassifier(**params) if method=='decision_tree' else RandomForestClassifier(**params))
                est.fit(tr[cols],tr.mt.astype(int))
                pack=dict(estimator=est,model=model,method=method,arm=arm,features=cols,regime='bn_en' if arm.startswith('bn_en') else 'bn_only',cut=.5)
                checkpoint=OUT/f'{model}_{method}_{arm}.joblib';joblib.dump(pack,checkpoint)
                r=route(pack,v);assert np.array_equal(r,route(joblib.load(checkpoint),v))
                correct=np.where(r,v.mt,v.dp)
                validation.append(dict(model=model,method=method,arm=arm,n=len(v),accuracy=100*correct.mean(),mt_share=100*r.mean()))
                fitted[model,method,arm]=pack
    pd.DataFrame(validation).to_csv(OUT/'validation_results.csv',index=False)
    pd.DataFrame(audit).to_csv(OUT/'split_audit.csv',index=False)
    freeze=OUT/'selected_on_validation.json'
    U.dump(freeze,dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),selection='No parameter/feature selection. All predefined ablation arms retained; no source-only fallback.',parameters=PARAMETERS,cutoff=.5,feature_sets=arms,checkpoints={str(p.relative_to(OUT)):U.sha(p) for p in sorted(OUT.glob('*.joblib'))}))
    frozen_hash=U.sha(freeze)
    rows,preds,corrects=[],[],{}
    for (model,method,arm),pack in fitted.items():
        t=d[d.model.eq(model)&d.split.eq('test')];r=route(pack,t);correct=np.where(r,t.mt,t.dp).astype(int)
        corrects[model,method,arm]=correct
        delta=100*(correct-t.dp.to_numpy());lo,hi=U.ci(delta,t.source_sha256)
        importance=pack['estimator'].feature_importances_
        en_importance=sum(v for c,v in zip(pack['features'],importance) if c in legacy+corrected)
        rows.append(dict(model=model,method=method,arm=arm,regime=pack['regime'],n=len(t),feature_count=len(pack['features']),accuracy=100*correct.mean(),dp_accuracy=100*t.dp.mean(),gain_vs_dp_pp=delta.mean(),ci_low=lo,ci_high=hi,mt_share=100*r.mean(),en_feature_importance=en_importance))
        preds.append(t[['item_key','source_sha256','benchmark','dp','mt']].assign(model=model,method=method,arm=arm,route_mt=r,correct=correct))
    paired=[]
    for model in sorted(d.model.unique()):
        t=d[d.model.eq(model)&d.split.eq('test')]
        for method in PARAMETERS:
            for before,after,meaning in COMPARISONS:
                a,b=corrects[model,method,before],corrects[model,method,after];delta=100*(b-a);lo,hi=U.ci(delta,t.source_sha256)
                paired.append(dict(model=model,method=method,before=before,after=after,comparison=meaning,n=len(t),before_accuracy=100*a.mean(),after_accuracy=100*b.mean(),gain_pp=delta.mean(),ci_low=lo,ci_high=hi,helped=int((b>a).sum()),harmed=int((b<a).sum())))
    pd.DataFrame(rows).to_csv(OUT/'results.csv',index=False);pd.DataFrame(paired).to_csv(OUT/'paired_comparison.csv',index=False)
    predictions=pd.concat(preds);predictions.to_csv(OUT/'predictions.csv',index=False)
    summary=predictions.groupby(['model','method','arm','benchmark']).agg(n=('correct','size'),accuracy=('correct','mean'),dp_accuracy=('dp','mean'),mt_share=('route_mt','mean')).reset_index()
    summary[['accuracy','dp_accuracy','mt_share']]*=100;summary.to_csv(OUT/'benchmark_results.csv',index=False)
    assert U.sha(freeze)==frozen_hash
    (OUT/'COMPLETE').write_text('Frozen selection SHA256: '+frozen_hash+'\n')
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=='__main__':main()
