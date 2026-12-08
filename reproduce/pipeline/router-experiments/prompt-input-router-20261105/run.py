import hashlib, json, os, sys
from pathlib import Path
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from routing import ROOT, load, choose
HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
pareto=load('prompt_pareto',ROOT/'router-experiments/pareto-tree-20261027/run.py')
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def route(est, method, cut, frame, cols):
    if method == 'pareto_tree': return est.predict(frame[cols]) == 1
    if cut is None: return np.zeros(len(frame), dtype=bool)
    return (est.predict_proba(frame[cols])[:, list(est.classes_).index(1)] > cut)

def fit(method, cols, train, val):
    candidates, fitted = [], []
    depths = pareto.DEPTHS if method == 'pareto_tree' else [None]
    for depth in depths:
        est = (DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=0)
               if method == 'pareto_tree' else RandomForestClassifier(n_estimators=300, min_samples_leaf=60, random_state=0, n_jobs=4))
        est.fit(train[cols], train.mt)
        for cut in ([None] if method == 'pareto_tree' else [.3,.35,.4,.45,.5,.55,.6,.65,.7,None]):
            r = route(est, method, cut, val, cols)
            correct = int(np.where(r, val.mt, val.dp).sum())
            c = dict(index=len(candidates), cut=cut, validation_correct=correct, validation_n=len(val), validation_accuracy=100*correct/len(val))
            if method == 'pareto_tree': c.update(max_depth=depth, leaves=int(est.get_n_leaves()))
            candidates.append(c); fitted.append(est)
    chosen = (pareto.choose_pareto(candidates) if method == 'pareto_tree'
              else max(candidates, key=lambda c: c['validation_correct']))
    return fitted[chosen['index']], dict(chosen), candidates

def clustered_ci(delta, sources):
    codes, unique = pd.factorize(sources)
    sums = np.bincount(codes, weights=delta)
    sizes = np.bincount(codes)
    rng = np.random.default_rng(17)
    vals = []
    for _ in range(2000):
        ix = rng.integers(0, len(unique), len(unique))
        vals.append(sums[ix].sum()/sizes[ix].sum())
    return np.percentile(vals, [2.5,97.5]).tolist()


def main():
    if not os.environ.get('SLURM_JOB_ID'): raise SystemExit('Use Slurm.')
    OUT.mkdir(exist_ok=False)
    paths=[ROOT/'router-experiments/artifact-informed-20261027/results/population_features.csv',
           ROOT/'router-experiments/linguistic-investigation-20261029/02_prompt_complexity/results_v2/source_features.csv',
           ROOT/'router-experiments/human-feature-router-20261105/results/review_features.csv',
           ROOT/'bn-translation-router/runs/v2_population/input.csv']
    data=pd.read_csv(paths[0]).merge(pd.read_csv(paths[1]),on='item_key',validate='many_to_one').merge(pd.read_csv(paths[2]),on='item_key',validate='many_to_one')
    prompts=pd.read_csv(paths[3],keep_default_na=False).set_index('item_key')
    bn=[c for c in data if c.startswith(('s_','c_'))]
    pair=bn+[c for c in data if c.startswith(('x_','a_','h_')) and c!='a_content_loss_probability' and not c.endswith('_train_residual')]
    arms={'bn_only':bn,'bn_en':pair}
    assert all(c.startswith(('s_','c_')) for c in bn)
    assert np.isfinite(data[pair].to_numpy(float)).all()
    code=list(HERE.glob('*.py'))+[HERE/'protocol.txt',Path(pareto.__file__),ROOT/'router-experiments/linguistic-investigation-20261029/features.py',ROOT/'router-experiments/artifact-informed-20261027/features.py',ROOT/'router-experiments/human-feature-router-20261105/features.py',ROOT/'bn-translation-router/src/bnrouter/research_features.py',ROOT/'bn-translation-router/src/bnrouter/text.py']
    (OUT/'manifest.json').write_text(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],input_hashes={str(p.relative_to(ROOT)):digest(p) for p in paths},code_hashes={str(p.relative_to(ROOT)):digest(p) for p in code},feature_sets=arms,answer_outputs_as_inputs=False,agreement_guard=False),indent=2))
    selected,fitted,audit={},[],[]
    for model,g in data.groupby('model'):
        assert g.item_key.is_unique and g.source_sha256.notna().all()
        sets={s:set(g.loc[g.split.eq(s),'source_sha256']) for s in ['train','val','test']}
        assert not sets['train']&sets['val'] and not sets['test']&(sets['train']|sets['val'])
        for s in sets: audit.append(dict(model=model,split=s,n=int(g.split.eq(s).sum()),sources=len(sets[s])))
        tr=g[g.split.eq('train')&g.dp.ne(g.mt)];v=g[g.split.eq('val')]
        selected[model]={}
        for regime,cols in arms.items():
            selected[model][regime]={}
            for method in ['pareto_tree','random_forest']:
                print('Training',model,regime,method,flush=True)
                est,choice,candidates=fit(method,cols,tr,v)
                pack=dict(estimator=est,method=method,cut=choice['cut'],features=cols,model=model,regime=regime)
                path=OUT/f'{model}_{regime}_{method}.joblib';joblib.dump(pack,path)
                assert np.array_equal(route(est,method,choice['cut'],v,cols),route(joblib.load(path)['estimator'],method,choice['cut'],v,cols))
                for row in v.sort_values('item_key').head(3).itertuples():
                    prompt=prompts.loc[row.item_key]
                    action,frame=choose(pack,prompt.direct_prompt,prompt.mt_prompt if regime=='bn_en' else None)
                    saved=v[v.item_key.eq(row.item_key)][cols].to_numpy(float)
                    assert np.allclose(frame.to_numpy(float),saved,atol=1e-8), 'Text/cache feature mismatch'
                    assert (action=='MTBP')==bool(route(est,method,choice['cut'],v[v.item_key.eq(row.item_key)],cols)[0])
                selected[model][regime][method]=dict(choice,features=cols,candidate_search=candidates)
                fitted.append(pack)
            selected[model][regime]['validation_winner']=max(['pareto_tree','random_forest'],key=lambda m:selected[model][regime][m]['validation_correct'])
    pd.DataFrame(audit).to_csv(OUT/'split_audit.csv',index=False)
    freeze=OUT/'selected_on_validation.json'
    freeze.write_text(json.dumps(dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),selected=selected),indent=2))
    frozen_hash=digest(freeze)
    rows,preds,corrects=[],[],{}
    for pack in fitted:
        model,regime,method=pack['model'],pack['regime'],pack['method']
        t=data[data.model.eq(model)&data.split.eq('test')]
        r=route(pack['estimator'],method,pack['cut'],t,pack['features'])
        correct=np.where(r,t.mt,t.dp).astype(int);delta=100*(correct-t.dp.to_numpy())
        lo,hi=clustered_ci(delta,t.source_sha256)
        rows.append(dict(model=model,regime=regime,method=method,n=len(t),accuracy=100*correct.mean(),dp_accuracy=100*t.dp.mean(),mt_accuracy=100*t.mt.mean(),gain_vs_dp_pp=delta.mean(),ci_low=lo,ci_high=hi,mt_share=100*r.mean(),validation_accuracy=selected[model][regime][method]['validation_accuracy'],validation_selected=method==selected[model][regime]['validation_winner']))
        preds.append(t[['item_key','source_sha256','benchmark','dp','mt']].assign(model=model,regime=regime,method=method,route_mt=r,correct=correct))
        corrects[model,regime,method]=correct
    paired=[]
    for model in selected:
        t=data[data.model.eq(model)&data.split.eq('test')]
        for method in ['pareto_tree','random_forest']:
            a,b=corrects[model,'bn_only',method],corrects[model,'bn_en',method]
            delta=100*(b-a);lo,hi=clustered_ci(delta,t.source_sha256)
            paired.append(dict(model=model,method=method,bn_accuracy=100*a.mean(),bn_en_accuracy=100*b.mean(),gain_pp=delta.mean(),ci_low=lo,ci_high=hi,helped=int((b>a).sum()),harmed=int((b<a).sum())))
    pd.DataFrame(rows).to_csv(OUT/'results.csv',index=False)
    pd.DataFrame(paired).to_csv(OUT/'paired_comparison.csv',index=False)
    predictions=pd.concat(preds);predictions.to_csv(OUT/'predictions.csv',index=False)
    sub=[]
    for keys,g in predictions.groupby(['model','regime','method','benchmark']):
        sub.append(dict(zip(['model','regime','method','benchmark'],keys),n=len(g),accuracy=100*g.correct.mean(),dp_accuracy=100*g.dp.mean(),mt_share=100*g.route_mt.mean()))
    pd.DataFrame(sub).to_csv(OUT/'benchmark_results.csv',index=False)
    assert digest(freeze)==frozen_hash
    (OUT/'COMPLETE').write_text(f'Frozen selection SHA256: {frozen_hash}\n')
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=='__main__': main()
