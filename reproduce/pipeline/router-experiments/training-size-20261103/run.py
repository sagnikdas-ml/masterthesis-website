import argparse
import hashlib
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT/'router-experiments/artifact-informed-20261027'
sys.path[:0] = [str(BASE), str(ROOT/'bn-translation-router/src')]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

legacy = load('size_legacy', BASE/'run.py')
from features import artifact_features
METHODS = legacy.METHODS
ARMS = legacy.ARMS
SEEDS = [17, 42, 2026]
TASKS = [(fraction, seed) for seed in SEEDS for fraction in [10,25,50,75]] + [(100,0)]
OUT = HERE/'results'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=lambda x: x.item())+'\n')
    tmp.replace(path)

def group_sample(train, fraction, seed):
    groups = train.groupby('source_sha256').benchmark.agg(lambda s: '|'.join(sorted(set(s))))
    selected = []
    for benchmark, hashes in groups.groupby(groups):
        order = sorted(hashes.index, key=lambda h: hashlib.sha256(f'{seed}:{h}'.encode()).hexdigest())
        count = len(order) if fraction == 100 else max(1, round(len(order)*fraction/100))
        selected.extend(order[:count])
    return train[train.source_sha256.isin(selected)].copy()

def prepare():
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():
        raise RuntimeError('Already prepared; preserve the frozen protocol')
    data = pd.read_csv(BASE/'results/population_features.csv')
    feature_sets = json.loads((BASE/'results/manifest.json').read_text())['feature_sets']
    audits, memberships = [], []
    for model, g in data.groupby('model'):
        assert not g.item_key.duplicated().any()
        assert g.groupby('source_sha256').split.nunique().max() == 1
        train = g[g.split.eq('train')]
        for fraction, seed in TASKS:
            selected = group_sample(train, fraction, seed)
            memberships.append(selected[['model','item_key','source_sha256','benchmark']].assign(fraction=fraction,seed=seed))
            for b, rows in [('all',selected),*list(selected.groupby('benchmark'))]:
                audits.append(dict(model=model,fraction=fraction,seed=seed,benchmark=b,n=len(rows),groups=rows.source_sha256.nunique(),informative_n=int(rows.dp.ne(rows.mt).sum())))
        for seed in SEEDS:
            sets = [set(group_sample(train,f,seed).item_key) for f in [10,25,50,75,100]]
            assert all(a <= b for a,b in zip(sets,sets[1:]))
    pd.concat(memberships).to_parquet(OUT/'training_membership.parquet',index=False)
    pd.DataFrame(audits).to_csv(OUT/'sample_counts.csv',index=False)
    keys = set(json.loads((BASE/'results/detector_training_keys.json').read_text()))
    synthetics = []
    paths = [ROOT/'rq2-translation-artifacts/sample/sample.csv',
             ROOT/'rq2-translation-artifacts/05_dropout/input_drop_10.csv',
             ROOT/'rq2-translation-artifacts/05_dropout/input_drop_25.csv']
    for label, path in enumerate(paths):
        source = pd.read_csv(path,keep_default_na=False)
        source = source[source.item_key.isin(keys)]
        features = pd.DataFrame([artifact_features(r.direct_prompt,r.mt_prompt) for r in source.itertuples()])
        features['item_key'] = source.item_key.to_numpy()
        features['corrupted'] = int(label > 0)
        synthetics.append(features)
    synthetic = pd.concat(synthetics,ignore_index=True)
    synthetic.to_parquet(OUT/'synthetic_features.parquet',index=False)
    inputs = [BASE/'results/population_features.csv',BASE/'results/manifest.json',BASE/'results/detector_training_keys.json',*paths]
    code = [Path(__file__),HERE/'report.py',BASE/'run.py',BASE/'features.py',Path(legacy.old.__file__),Path(legacy.trees.__file__),Path(legacy.old.simple.__file__)]
    dump(OUT/'protocol.json',dict(
        fractions=[10,25,50,75,100],seeds=SEEDS,tasks=TASKS,methods=METHODS,arms=ARMS,feature_sets=feature_sets,
        sampling='Nested SHA256-randomized prefixes of source groups stratified by benchmark. Fractions of all train groups before informative-case filtering; actual row counts reported. Same samples for every variant and matching source populations across answer models.',
        target='MT correctness on selected training items where DP and MT correctness disagree',
        preprocessing='Refit synthetic content-loss detector and benchmark length medians on selected training keys only. No all-training learned features reused at reduced fractions.',
        selection='Existing per-family search space on unchanged validation. Final model/fraction/arm selected by mean validation accuracy across subsampling seeds; ties prefer larger fraction then fixed method/arm order. Always-DP and always-MTBP included in final selection. Never pick the best seed.',
        repetitions='Three subset seeds at 10/25/50/75; estimator seeds remain original 0. 100% once because sampling seeds then give identical data.',
        evaluation='Freeze all choices before test evaluation. Previously inspected test is exploratory. Means and SD describe subset variability, not confidence intervals. Report per-benchmark and paired source bootstrap for selected router vs DP.',
        inputs_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in code},
        membership_sha256=sha(OUT/'training_membership.parquet'),synthetic_sha256=sha(OUT/'synthetic_features.parquet')))
    print(pd.DataFrame(audits).query("benchmark == 'all'").to_string(index=False),flush=True)

def recalibrate(frame, selected, synthetic):
    frame = frame.copy()
    for col in ['a_stem_log_char_ratio','a_stem_log_word_ratio']:
        med = selected.groupby('benchmark')[col].median()
        assert frame.benchmark.isin(med.index).all()
        frame[col+'_train_residual'] = frame[col]-frame.benchmark.map(med)
    syn = synthetic[synthetic.item_key.isin(selected.item_key)]
    columns = [c for c in synthetic if c not in ['item_key','corrupted']]
    assert set(syn.corrupted)=={0,1} and syn.item_key.nunique() > 0
    detector = DecisionTreeClassifier(max_depth=3,min_samples_leaf=20,class_weight='balanced',random_state=0)
    detector.fit(syn[columns],syn.corrupted)
    frame['a_content_loss_probability'] = detector.predict_proba(frame[columns])[:,list(detector.classes_).index(1)]
    return frame, sorted(syn.item_key.unique())

def train_task(index):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Training runs through Slurm')
    protocol = json.loads((OUT/'protocol.json').read_text())
    for relative, expected in {**protocol['inputs_sha256'],**protocol['code_sha256']}.items():
        assert sha(ROOT/relative)==expected, f'Changed input/code: {relative}'
    assert sha(OUT/'training_membership.parquet')==protocol['membership_sha256']
    assert sha(OUT/'synthetic_features.parquet')==protocol['synthetic_sha256']
    fraction,seed = TASKS[index]
    dest = OUT/f'f{fraction:03d}_s{seed}'
    dest.mkdir(exist_ok=True)
    if (dest/'COMPLETE').exists():
        print('Already complete',dest);return
    if (dest/'selected_on_validation.json').exists():
        raise RuntimeError('Task was frozen already; inspect before retry')
    data = pd.read_csv(BASE/'results/population_features.csv')
    membership = pd.read_parquet(OUT/'training_membership.parquet')
    synthetic = pd.read_parquet(OUT/'synthetic_features.parquet')
    frozen, predictions, metrics, preproc = [], [], [], {}
    for model,g in data.groupby('model'):
        keys = set(membership.loc[membership.model.eq(model)&membership.fraction.eq(fraction)&membership.seed.eq(seed),'item_key'])
        selected = g[g.item_key.isin(keys)]
        g,detector_keys = recalibrate(g,selected,synthetic)
        g = g.assign(mt_ok=g.mt.astype(int),dp_ok=g.dp.astype(int))
        train = g[g.item_key.isin(keys)&g.dp.ne(g.mt)]
        val = g[g.split.eq('val')]
        assert train.mt_ok.nunique()==2 and train.split.eq('train').all()
        preproc[model] = dict(train_n=len(selected),informative_n=len(train),detector_keys=detector_keys)
        for method in METHODS:
            for arm in ARMS:
                print('Fit',fraction,seed,model,method,arm,flush=True)
                columns = protocol['feature_sets'][method][arm]
                fit = legacy.trees.fit_select if method=='pareto_tree' else legacy.old.fit_select
                chosen,route,explanation = fit(method,columns,train,val)
                record = dict(model=model,method=method,arm=arm,fraction=fraction,seed=seed,**chosen)
                frozen.append((record,route,g))
                (dest/f'{model}_{method}_{arm}.txt').write_text(explanation['text']+'\n')
    dump(dest/'selected_on_validation.json',dict(time=datetime.now(timezone.utc).isoformat(),choices=[r for r,_,_ in frozen],preprocessing=preproc))
    for record,route,g in frozen:
        for split in ['val','test']:
            held = g[g.split.eq(split)]
            routed = np.asarray(route(held),bool)
            correct = np.where(routed,held.mt_ok,held.dp_ok)
            prediction = held[['item_key','source_sha256','benchmark','dp_ok','mt_ok']].copy()
            for key in ['model','method','arm','fraction','seed']: prediction[key]=record[key]
            prediction['split']=split;prediction['route_mt']=routed;prediction['correct']=correct
            predictions.append(prediction)
            for benchmark,h in [('all',prediction),*list(prediction.groupby('benchmark'))]:
                metrics.append({**{k:record[k] for k in ['model','method','arm','fraction','seed']},'split':split,'benchmark':benchmark,
                    'n':len(h),'router':100*h.correct.mean(),'DP':100*h.dp_ok.mean(),'MTBP':100*h.mt_ok.mean(),
                    'oracle':100*np.maximum(h.dp_ok,h.mt_ok).mean(),'gain_pp':100*(h.correct-h.dp_ok).mean(),
                    'translation_rate':100*h.route_mt.mean(),'rescues':int((h.correct>h.dp_ok).sum()),'harms':int((h.correct<h.dp_ok).sum())})
    pd.concat(predictions).to_parquet(dest/'predictions.parquet',index=False)
    pd.DataFrame(metrics).to_csv(dest/'metrics.csv',index=False)
    (dest/'COMPLETE').write_text(sha(dest/'selected_on_validation.json')+'\n')
    print('COMPLETE',dest,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','train']);parser.add_argument('--task',type=int)
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    else:train_task(args.task)
