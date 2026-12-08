import hashlib,json,os,sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.ensemble import RandomForestClassifier
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
PARENT=ROOT/'router-experiments/artifact-informed-20261027/results';OUT=HERE/'results'


def route_path(tree,values,columns):
    node=0;steps=[]
    while tree.tree_.children_left[node]!=tree.tree_.children_right[node]:
        j=tree.tree_.feature[node];cut=tree.tree_.threshold[node];left=values[j]<=cut
        steps.append({'feature':columns[j],'value':float(values[j]),'threshold':float(cut),'branch':'<=' if left else '>'})
        node=tree.tree_.children_left[node] if left else tree.tree_.children_right[node]
    probability=tree.predict_proba(values.reshape(1,-1))[0,1]
    return {'steps':steps,'leaf':int(node),'p_mt_correct':float(probability)}


def main():
    assert os.environ.get('SLURM_JOB_ID')
    OUT.mkdir(exist_ok=True)
    frozen=json.loads((PARENT/'selected_on_validation.json').read_text())['selected']
    data=pd.read_csv(PARENT/'population_features.csv')
    data=data[data.split.isin(['train','val'])].copy()
    audit=[];permutations=[];examples=[];leaves=[]
    for model,g in data.groupby('model'):
        train=g[g.split.eq('train')&g.dp.ne(g.mt)];val=g[g.split.eq('val')].reset_index(drop=True)
        for method in ['pareto_tree','random_forest']:
            for arm in ['model_signals','learned_content_loss']:
                settings=frozen[model][method][arm];cols=settings['features']
                X=train[cols].to_numpy(float); V=val[cols].to_numpy(float)
                if method=='pareto_tree':
                    fitted=DecisionTreeClassifier(max_depth=settings['max_depth'],min_samples_leaf=20,random_state=0).fit(X,train.mt.astype(int))
                    cutoff=.5
                    decide=lambda a: fitted.predict(a)==1
                else:
                    fitted=RandomForestClassifier(n_estimators=300,min_samples_leaf=60,random_state=0,n_jobs=4).fit(X,train.mt.astype(int))
                    cutoff=settings['cut']
                    agree_index=cols.index('agree')
                    decide=lambda a: np.zeros(len(a),bool) if cutoff is None else ((fitted.predict_proba(a)[:,1]>cutoff)&(a[:,agree_index]==0))
                probability=fitted.predict_proba(V)[:,1];route=decide(V)
                correct=np.where(route,val.mt,val.dp);accuracy=100*correct.mean()
                assert abs(accuracy-settings['validation_accuracy'])<1e-8
                tag=f'{model}_{method}_{arm}'
                joblib.dump({'model':fitted,'features':cols,'cut':cutoff},OUT/f'{tag}.joblib')
                audit.append({'model':model,'method':method,'features':arm,'validation_accuracy':accuracy,'cutoff':cutoff,'n':len(val)})
                if method=='pareto_tree':
                    (OUT/f'{tag}.txt').write_text(export_text(fitted,feature_names=cols,decimals=8,max_depth=20))
                    leaf_ids=fitted.apply(V)
                    for leaf in sorted(set(leaf_ids)):
                        mask=leaf_ids==leaf
                        leaves.append({'model':model,'features':arm,'leaf':int(leaf),'n':int(mask.sum()),'route':'MT' if route[mask][0] else 'DP','p_mt_correct':probability[mask][0],
                                       'DP_accuracy':100*val.dp[mask].mean(),'MT_accuracy':100*val.mt[mask].mean(),
                                       'routed_rescues':int((route[mask]&(val.mt[mask].to_numpy()>val.dp[mask].to_numpy())).sum()),
                                       'routed_harms':int((route[mask]&(val.mt[mask].to_numpy()<val.dp[mask].to_numpy())).sum())})
                else:
                    importance=pd.DataFrame({'feature':cols,'impurity_importance':fitted.feature_importances_}).sort_values('impurity_importance',ascending=False)
                    importance.to_csv(OUT/f'{tag}_importance.csv',index=False)
                    groups={'all_model_outputs':[j for j,c in enumerate(cols) if not c.startswith(('x_','a_','s_'))],
                            'all_artifact_checks':[j for j,c in enumerate(cols) if c.startswith(('x_','a_'))],
                            'cross_model_agreement':[j for j,c in enumerate(cols) if c in ['o_agree_dp','o_agree_mt']],
                            'content_loss_detector':[j for j,c in enumerate(cols) if c=='a_content_loss_probability']}
                    for name,indices in groups.items():
                        if not indices:continue
                        losses=[]
                        for seed in range(10):
                            rng=np.random.default_rng(seed);permuted=V.copy();order=rng.permutation(len(V))
                            permuted[:,indices]=V[order][:,indices]
                            disrupted=100*np.where(decide(permuted),val.mt,val.dp).mean()
                            losses.append(accuracy-disrupted)
                        permutations.append({'model':model,'features':arm,'group':name,'mean_accuracy_loss_pp':np.mean(losses),'min':min(losses),'max':max(losses)})
                categories={'rescued':route&(val.mt.to_numpy()>val.dp.to_numpy()),'harmed':route&(val.mt.to_numpy()<val.dp.to_numpy()),
                            'missed_rescue':~route&(val.mt.to_numpy()>val.dp.to_numpy())}
                for kind,mask in categories.items():
                    candidates=np.flatnonzero(mask)
                    if not len(candidates):continue
                    index=int(candidates[0]);value=V[index]
                    item={'model':model,'method':method,'features':arm,'case':kind,'item_key':val.item_key.iloc[index],
                          'score':float(probability[index]),'cutoff':cutoff,'route':'MT' if route[index] else 'DP',
                          'DP_correct':int(val.dp.iloc[index]),'MT_correct':int(val.mt.iloc[index])}
                    if method=='pareto_tree':item['path']=route_path(fitted,value,cols)
                    else:
                        scores=np.array([t.predict_proba(value.reshape(1,-1))[0,1] for t in fitted.estimators_])
                        item['mean_tree_probability']=float(scores.mean())
                        item['fraction_tree_majorities_for_MT']=float((scores>.5).mean())
                        selected_tree_indices=np.unique(np.argsort(scores)[[0,len(scores)//2,-1]])
                        item['illustrative_tree_paths']={str(i):route_path(fitted.estimators_[i],value,cols) for i in selected_tree_indices}
                        item['agreement_guard_passed']=bool(val.agree.iloc[index]==0)
                    examples.append(item)
    pd.DataFrame(audit).to_csv(OUT/'reconstruction_checks.csv',index=False)
    pd.DataFrame(permutations).to_csv(OUT/'validation_permutation.csv',index=False)
    pd.DataFrame(leaves).to_csv(OUT/'validation_leaves.csv',index=False)
    (OUT/'validation_cases.json').write_text(json.dumps(examples,indent=2))
    (OUT/'manifest.json').write_text(json.dumps({'scope':'Frozen-model reconstruction; training fits and validation diagnostics only. No test scoring.',
        'selection_sha256':hashlib.sha256((PARENT/'selected_on_validation.json').read_bytes()).hexdigest(),'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'job_id':os.environ['SLURM_JOB_ID']},indent=2))
    (OUT/'COMPLETE').write_text('Frozen validation accuracies reproduced. Test not evaluated.\n')
    print(pd.DataFrame(permutations).to_string(index=False),flush=True)

if __name__=='__main__':main()
