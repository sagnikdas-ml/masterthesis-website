import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'bn-translation-router/src'))
from bnrouter.research import CROSS
from bnrouter.classifier_sweep import FEATURES
from features import review_features
spec = importlib.util.spec_from_file_location('pareto', ROOT/'router-experiments/pareto-tree-20261027/run.py')
pareto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pareto)
OUT = HERE/'results'
ARMS = ['model_signals', 'model_plus_review', 'existing_artifacts', 'existing_plus_review']

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def route(est, method, cut, frame, cols):
    if method == 'pareto_tree': return est.predict(frame[cols]) == 1
    if cut is None: return np.zeros(len(frame), dtype=bool)
    return (est.predict_proba(frame[cols])[:, list(est.classes_).index(1)] > cut) & frame.agree.eq(0).to_numpy()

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
    if not os.environ.get('SLURM_JOB_ID'): raise SystemExit('Submit run.slurm for training.')
    OUT.mkdir(exist_ok=False)
    population = ROOT/'router-experiments/artifact-informed-20261027/results/population_features.csv'
    prompts = ROOT/'bn-translation-router/runs/v2_population/input.csv'
    review = ROOT/'human-annotation-20261029/Review_Sheet_Oct2026 - reviewer1.csv'
    inputs = [population, prompts, review]
    sources = list(HERE.glob('*.py')) + [HERE/'protocol.txt', Path(pareto.__file__), ROOT/'bn-translation-router/src/bnrouter/research_features.py', ROOT/'bn-translation-router/src/bnrouter/text.py']
    manifest = dict(job_id=os.environ['SLURM_JOB_ID'], inputs={str(p.relative_to(ROOT)):digest(p) for p in inputs}, code={str(p.relative_to(ROOT)):digest(p) for p in sources}, test_status='Exploratory reused test; review-informed hypotheses include previously reviewed test cases.', seed=0, bootstrap='2000 paired source-cluster resamples, seed 17; unadjusted intervals')
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2))
    data = pd.read_csv(population)
    inp = pd.read_csv(prompts, keep_default_na=False)
    inp = inp[inp.item_key.isin(data.item_key)]
    assert inp.item_key.is_unique
    print('Building review features:', len(inp), flush=True)
    feat = pd.DataFrame([review_features(r.direct_prompt, r.mt_prompt) for r in inp.itertuples()])
    hcols = list(feat)
    feat.insert(0, 'item_key', inp.item_key.to_numpy())
    feat.to_csv(OUT/'review_features.csv', index=False)
    data = data.merge(feat, on='item_key', how='left', validate='many_to_one')
    assert np.isfinite(data[hcols].to_numpy(float)).all()
    artifacts = [c for c in data if c.startswith(('x_', 'a_'))]
    selected, fitted, audit = {}, [], []
    for model, g in data.groupby('model', sort=True):
        sets = {s:set(g.loc[g.split.eq(s), 'source_sha256']) for s in ['train','val','test']}
        assert not sets['train'] & sets['val'] and not sets['test'] & (sets['train'] | sets['val'])
        assert g.item_key.is_unique and g.source_sha256.notna().all()
        for s in sets:
            keys = sorted(g.loc[g.split.eq(s), 'item_key'])
            audit.append(dict(model=model, split=s, n=len(keys), source_groups=len(sets[s]), keys_sha256=hashlib.sha256('\n'.join(keys).encode()).hexdigest()))
        train = g[g.split.eq('train') & g.dp.ne(g.mt)]
        val = g[g.split.eq('val')]
        selected[model] = {}
        for method in ['random_forest','pareto_tree']:
            base = list(CROSS) if method == 'random_forest' else list(FEATURES)+['s_log_chars']
            arms = dict(zip(ARMS, [base, base+hcols, base+artifacts, base+artifacts+hcols]))
            selected[model][method] = {}
            for arm, cols in arms.items():
                cols = list(dict.fromkeys(cols))
                assert not set(cols) & {'dp','mt','gold','delta','harm','rescue','split','benchmark','source_sha256'}
                assert np.isfinite(g[cols].to_numpy(float)).all()
                print('Training', model, method, arm, flush=True)
                est, choice, candidates = fit(method, cols, train, val)
                selected[model][method][arm] = dict(choice, features=cols, candidate_search=candidates)
                bundle = dict(estimator=est, method=method, cut=choice['cut'], features=cols, arm=arm, model=model)
                checkpoint = OUT/f'{model}_{method}_{arm}.joblib'
                joblib.dump(bundle, checkpoint)
                restored = joblib.load(checkpoint)
                assert np.array_equal(route(est, method, choice['cut'], val, cols), route(restored['estimator'], method, restored['cut'], val, restored['features']))
                pd.DataFrame({'feature':cols,'importance':est.feature_importances_}).sort_values('importance',ascending=False).to_csv(OUT/f'{model}_{method}_{arm}_importance.csv',index=False)
                if method == 'pareto_tree': (OUT/f'{model}_{method}_{arm}_rules.txt').write_text(export_text(est, feature_names=cols))
                fitted.append((model,method,arm,bundle))
            selected[model][method]['validation_winner'] = max(ARMS, key=lambda a:selected[model][method][a]['validation_correct'])
    pd.DataFrame(audit).to_csv(OUT/'split_audit.csv',index=False)
    freeze = OUT/'selected_on_validation.json'
    freeze.write_text(json.dumps(dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(), selected=selected),indent=2))
    frozen_hash = digest(freeze)
    rows, predictions, corrects = [], [], {}
    for model,method,arm,b in fitted:
        t = data[data.model.eq(model) & data.split.eq('test')]
        r = route(b['estimator'],method,b['cut'],t,b['features'])
        correct = np.where(r,t.mt,t.dp).astype(int)
        corrects[model,method,arm] = correct
        rows.append(dict(model=model,method=method,arm=arm,n=len(t),accuracy=100*correct.mean(),dp_accuracy=100*t.dp.mean(),mt_accuracy=100*t.mt.mean(),mt_share=100*r.mean(),validation_selected=arm==selected[model][method]['validation_winner']))
        predictions.append(t[['item_key','source_sha256','benchmark','dp','mt']].assign(model=model,method=method,arm=arm,route_mt=r,correct=correct))
    paired = []
    for model in selected:
        t = data[data.model.eq(model) & data.split.eq('test')]
        for method in ['random_forest','pareto_tree']:
            for baseline, arm in [('model_signals','model_plus_review'),('existing_artifacts','existing_plus_review')]:
                a,b = corrects[model,method,baseline],corrects[model,method,arm]
                delta = 100*(b-a)
                lo,hi = clustered_ci(delta,t.source_sha256)
                paired.append(dict(model=model,method=method,baseline=baseline,arm=arm,n=len(t),baseline_accuracy=100*a.mean(),review_accuracy=100*b.mean(),gain_pp=delta.mean(),ci_low=lo,ci_high=hi,helped=int((b>a).sum()),harmed=int((b<a).sum())))
    assert digest(freeze) == frozen_hash
    pd.DataFrame(rows).to_csv(OUT/'results.csv',index=False)
    pd.DataFrame(paired).to_csv(OUT/'paired_comparison.csv',index=False)
    pd.concat(predictions).to_csv(OUT/'predictions.csv',index=False)
    (OUT/'COMPLETE').write_text(f'Frozen selection SHA256: {frozen_hash}\n')
    print(pd.DataFrame(paired).to_string(index=False), flush=True)

if __name__ == '__main__': main()
