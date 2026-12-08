import hashlib
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / 'router-experiments/simple-explainable-20261027'
sys.path.insert(0, str(OLD))
spec = importlib.util.spec_from_file_location('simple_explainable', OLD / 'run.py')
simple = importlib.util.module_from_spec(spec)
spec.loader.exec_module(simple)
from bnrouter.research import CROSS, bootstrap_mean

OUT = HERE / 'results'
METHODS = ['pareto_tree']
DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12]
ARMS = ['without_artifacts', 'with_artifacts']
SEED = 0


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def choose_pareto(candidates):
    frontier = []
    for c in candidates:
        dominated = any(
            other['validation_correct'] >= c['validation_correct']
            and other['leaves'] <= c['leaves']
            and (other['validation_correct'] > c['validation_correct']
                 or other['leaves'] < c['leaves'])
            for other in candidates
        )
        c['pareto'] = not dominated
        if not dominated:
            frontier.append(c)
    accuracy = [c['validation_correct'] for c in frontier]
    size = [c['leaves'] for c in frontier]
    for c in candidates:
        accuracy_loss = (max(accuracy) - c['validation_correct']) / max(1, max(accuracy) - min(accuracy))
        size_cost = (c['leaves'] - min(size)) / max(1, max(size) - min(size))
        c['ideal_distance_squared'] = accuracy_loss ** 2 + size_cost ** 2
    chosen = min(frontier, key=lambda c: (c['ideal_distance_squared'], c['leaves'], c['max_depth']))
    return chosen


def fit_select(method, columns, train, val):
    assert method == 'pareto_tree'
    assert train.split.eq('train').all() and val.split.eq('val').all()
    fitted, candidates = {}, []
    for depth in DEPTHS:
        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=SEED)
        tree.fit(train[columns], train.mt_ok)
        route = tree.predict(val[columns]) == 1
        correct = int(np.where(route, val.mt_ok, val.dp_ok).sum())
        candidates.append({'max_depth': depth, 'actual_depth': int(tree.get_depth()),
                           'leaves': int(tree.get_n_leaves()), 'validation_correct': correct,
                           'validation_n': len(val), 'validation_accuracy': 100 * correct / len(val)})
        fitted[depth] = tree
    chosen = choose_pareto(candidates).copy()
    tree = fitted[chosen['max_depth']]
    chosen['candidate_search'] = candidates
    route = lambda f: tree.predict(f[columns]) == 1
    return chosen, route, {'text': export_text(tree, feature_names=columns, max_depth=20),
                           'table': pd.DataFrame(candidates)}


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        raise SystemExit('Run training through the GPU Slurm launcher.')
    OUT.mkdir(exist_ok=True)
    if (OUT / 'selected_on_validation.json').exists():
        raise SystemExit('Selection already frozen; use a new experiment directory for another run.')
    data = simple.C.load()
    artifacts = [c for c in data if c.startswith('x_')]
    assert artifacts
    simple_base = [c for c in simple.compact_columns(data) if not c.startswith('x_')]
    feature_sets = {}
    for method in METHODS:
        base = list(CROSS) if method == 'random_forest' else simple_base
        feature_sets[method] = {'without_artifacts': base,
                                'with_artifacts': list(dict.fromkeys(base + artifacts))}
        assert set(feature_sets[method]['with_artifacts']) - set(base) == set(artifacts)
        assert not any(c.startswith('x_') for c in base)
        assert not (set(base + artifacts) & simple.C.LABEL_OR_META)
    inputs = [ROOT / 'bn-translation-router/runs/rq2_rq3_v3/population_signals.csv']
    inputs += [ROOT / f'bn-translation-router/runs/v2_population/{m}/logprobs.csv'
               for m in simple.C.MODELS]
    sources = [Path(__file__), OLD / 'run.py', ROOT / 'decision-tree-router/data.py',
               ROOT / 'decision-tree-router/common.py',
               ROOT / 'bn-translation-router/src/bnrouter/research.py',
               ROOT / 'bn-translation-router/src/bnrouter/classifier_sweep.py']
    manifest = {'seed': SEED, 'job_id': os.environ['SLURM_JOB_ID'],
                'features': feature_sets, 'removed_features': artifacts,
                'scope': 'Remove x_* only; keep DP/MT output signals and existing source features.',
                'selection': 'Same search per paired method; independent validation selection per arm.',
                'target': 'MT correctness on train items where DP and MT correctness differ.',
                'test_status': 'Exploratory previously inspected source-disjoint test split.',
                'depth_candidates': DEPTHS,
                'min_samples_leaf': 20,
                'pareto_selection': 'Maximize validation accuracy, minimize leaves; closest normalized ideal point; ties: fewer leaves, then smaller max_depth.',
                'bootstrap': {'paired': True, 'repetitions': 1000, 'seed': 17},
                'input_sha256': {str(p.relative_to(ROOT)): digest(p) for p in inputs},
                'code_sha256': {str(p.relative_to(ROOT)): digest(p) for p in sources}}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    selected, fitted_all, audit, tests = {}, [], [], {}
    for model in simple.C.MODELS:
        frame = data[data.model.eq(model)].copy()
        frame = frame.assign(mt_ok=frame.mt.astype(int), dp_ok=frame.dp.astype(int))
        sources_by_split = {s: set(frame.loc[frame.split.eq(s), 'source_sha256'])
                            for s in ['train', 'val', 'test']}
        assert not sources_by_split['train'] & sources_by_split['val']
        assert not sources_by_split['test'] & (sources_by_split['train'] | sources_by_split['val'])
        for split in sources_by_split:
            items = frame[frame.split.eq(split)]
            assert items.item_key.is_unique
            audit.append({'model': model, 'split': split, 'n': len(items),
                          'item_keys_sha256': hashlib.sha256('\n'.join(sorted(items.item_key)).encode()).hexdigest()})
        train = frame[frame.split.eq('train') & frame.dp.ne(frame.mt)]
        val = frame[frame.split.eq('val')]
        tests[model] = frame[frame.split.eq('test')]
        selected[model] = {}
        for method in METHODS:
            selected[model][method] = {}
            for arm in ARMS:
                print('Selecting', model, method, arm, flush=True)
                cols = feature_sets[method][arm]
                chosen, route, fitted = fit_select(method, cols, train, val)
                selected[model][method][arm] = {**chosen, 'features': cols}
                fitted_all.append((model, method, arm, route))
                stem = OUT / f'explain_{method}_{arm}_{model}'
                stem.with_suffix('.txt').write_text(fitted['text'] + '\n')
                if fitted['table'] is not None:
                    fitted['table'].to_csv(stem.with_suffix('.csv'), index=False)
    pd.DataFrame(audit).to_csv(OUT / 'split_audit.csv', index=False)
    frozen = OUT / 'selected_on_validation.json'
    frozen.write_text(json.dumps({'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
                                  'selected': selected}, indent=2) + '\n')
    frozen_hash = digest(frozen)
    rows, predictions, correctness = [], [], {}
    for model, method, arm, route_fn in fitted_all:
        test = tests[model]
        route = np.asarray(route_fn(test), dtype=bool)
        assert route.shape == (len(test),)
        correct = np.where(route, test.mt_ok, test.dp_ok)
        correctness[model, method, arm] = correct
        delta = 100 * (correct - test.dp_ok.to_numpy())
        lo, hi = bootstrap_mean(delta)
        rows.append({'model': model, 'method': method, 'artifacts': arm, 'n': len(test),
                     'DP': 100 * test.dp_ok.mean(), 'MT': 100 * test.mt_ok.mean(),
                     'router': 100 * correct.mean(), 'gain_pp': delta.mean(),
                     'ci_low': lo, 'ci_high': hi,
                     'oracle_gain_pp': 100 * (np.maximum(test.dp_ok, test.mt_ok) - test.dp_ok).mean(),
                     'MT_route_share': 100 * route.mean()})
        predictions.append(pd.DataFrame({'model': model, 'method': method, 'artifacts': arm,
                                         'item_key': test.item_key.to_numpy(), 'route_mt': route,
                                         'dp_ok': test.dp_ok.to_numpy(), 'mt_ok': test.mt_ok.to_numpy(),
                                         'correct': correct}))
    paired = []
    for model in simple.C.MODELS:
        for method in METHODS:
            with_a = correctness[model, method, 'with_artifacts']
            without = correctness[model, method, 'without_artifacts']
            delta = 100 * (with_a - without)
            lo, hi = bootstrap_mean(delta)
            paired.append({'model': model, 'method': method, 'n': len(delta),
                           'with_artifacts': 100 * with_a.mean(),
                           'without_artifacts': 100 * without.mean(),
                           'artifact_gain_pp': delta.mean(), 'ci_low': lo, 'ci_high': hi,
                           'helped_items': int((with_a > without).sum()),
                           'harmed_items': int((with_a < without).sum())})
    assert digest(frozen) == frozen_hash
    pd.DataFrame(rows).to_csv(OUT / 'results.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(OUT / 'predictions.csv', index=False)
    pd.DataFrame(paired).to_csv(OUT / 'paired_comparison.csv', index=False)
    (OUT / 'COMPLETE').write_text(f'Frozen selection SHA256: {frozen_hash}\n'
                                 'Both arms scored once after all validation choices were frozen.\n')
    print(pd.DataFrame(paired).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
