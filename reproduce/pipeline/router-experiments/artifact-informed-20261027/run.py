import hashlib,importlib.util,json,os,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

old=load('old_ablation',ROOT/'router-experiments/artifact-ablation-20261027/run.py')
trees=load('pareto_ablation',ROOT/'router-experiments/pareto-tree-20261027/run.py')
from prepare import prepare
from bnrouter.research import CROSS,bootstrap_mean
from bnrouter.classifier_sweep import FEATURES
OUT=HERE/'results'
METHODS=['random_forest','pareto_tree','scoring_system','threshold_rule']
ARMS=['model_signals','existing_artifacts','richer_artifacts','learned_content_loss']

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if not os.environ.get('SLURM_JOB_ID'):raise SystemExit('Use Slurm.')
    OUT.mkdir(exist_ok=True)
    if (OUT/'selected_on_validation.json').exists():raise SystemExit('Already frozen; do not overwrite.')
    data=prepare(OUT)
    artifact=[c for c in data if c.startswith('x_')]
    richer=[c for c in data if c.startswith('a_') and c!='a_content_loss_probability']
    feature_sets={}
    for method in METHODS:
        base=list(CROSS) if method=='random_forest' else list(FEATURES)+['s_log_chars']
        feature_sets[method]={ARMS[0]:base,ARMS[1]:base+artifact,
                              ARMS[2]:base+artifact+richer,
                              ARMS[3]:base+artifact+richer+['a_content_loss_probability']}
    manifest={'job_id':os.environ['SLURM_JOB_ID'],'feature_sets':feature_sets,
              'split':'Existing source-disjoint split; same test items in all conditions.',
              'target':'MT correctness on training items where route correctness differs.',
              'detector':'Depth-3 tree trained on RQ2 training-only synthetic dropout; source-grouped synthetic holdout AUC.',
              'scope':'All arms retain DP/MT model outputs. Richer features are proxies, not verified semantic omissions. No back-translation yet.',
              'test_status':'Exploratory reused test; all choices frozen first.',
              'code_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),HERE/'prepare.py',HERE/'features.py',Path(old.__file__),Path(trees.__file__),ROOT/'router-experiments/simple-explainable-20261027/run.py']},
              'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'bn-translation-router/runs/rq2_rq3_v3/population_signals.csv',ROOT/'bn-translation-router/runs/v2_population/input.csv',ROOT/'rq2-translation-artifacts/sample/sample.csv',ROOT/'rq2-translation-artifacts/05_dropout/input_drop_10.csv',ROOT/'rq2-translation-artifacts/05_dropout/input_drop_25.csv']}}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    selected={};fitted=[];tests={}
    for model,g in data.groupby('model'):
        g=g.assign(mt_ok=g.mt.astype(int),dp_ok=g.dp.astype(int))
        train=g[g.split.eq('train')&g.dp.ne(g.mt)];val=g[g.split.eq('val')];tests[model]=g[g.split.eq('test')]
        selected[model]={}
        for method in METHODS:
            selected[model][method]={}
            for arm in ARMS:
                print('Select',model,method,arm,flush=True)
                cols=feature_sets[method][arm]
                assert not set(cols)&{'dp','mt','gold','delta','harm','rescue','split','source_sha256'}
                fn=trees.fit_select if method=='pareto_tree' else old.fit_select
                chosen,route,explain=fn(method,cols,train,val)
                selected[model][method][arm]={**chosen,'features':cols}
                fitted.append((model,method,arm,route))
                (OUT/f'explain_{model}_{method}_{arm}.txt').write_text(explain['text']+'\n')
                if explain['table'] is not None:explain['table'].to_csv(OUT/f'explain_{model}_{method}_{arm}.csv',index=False)
    freeze=OUT/'selected_on_validation.json'
    freeze.write_text(json.dumps({'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'selected':selected},indent=2))
    frozen_hash=sha(freeze)
    results=[];preds=[];corrects={}
    for model,method,arm,fn in fitted:
        t=tests[model];route=np.asarray(fn(t),bool);correct=np.where(route,t.mt_ok,t.dp_ok)
        corrects[model,method,arm]=correct
        gain=100*(correct-t.dp_ok.to_numpy());lo,hi=bootstrap_mean(gain)
        results.append({'model':model,'method':method,'features':arm,'n':len(t),'DP':100*t.dp_ok.mean(),
                        'router':100*correct.mean(),'gain_pp':gain.mean(),'ci_low':lo,'ci_high':hi,
                        'MT_route_share':100*route.mean()})
        preds.append(pd.DataFrame({'model':model,'method':method,'features':arm,'item_key':t.item_key.to_numpy(),'correct':correct,'route_mt':route,'dp_ok':t.dp_ok.to_numpy(),'mt_ok':t.mt_ok.to_numpy()}))
    paired=[]
    for model in tests:
        for method in METHODS:
            for arm in ARMS[1:]:
                base=corrects[model,method,ARMS[0]];now=corrects[model,method,arm]
                delta=100*(now-base);lo,hi=bootstrap_mean(delta)
                paired.append({'model':model,'method':method,'features':arm,'n':len(base),
                               'baseline_accuracy':100*base.mean(),'artifact_accuracy':100*now.mean(),
                               'artifact_gain_pp':delta.mean(),'ci_low':lo,'ci_high':hi,
                               'helped':int((now>base).sum()),'harmed':int((now<base).sum())})
    assert sha(freeze)==frozen_hash
    pd.DataFrame(results).to_csv(OUT/'results.csv',index=False)
    pd.DataFrame(paired).to_csv(OUT/'paired_comparison.csv',index=False)
    pd.concat(preds,ignore_index=True).to_csv(OUT/'predictions.csv',index=False)
    (OUT/'COMPLETE').write_text('Frozen selection SHA256: '+frozen_hash+'\nAll test routes evaluated once after selection.\n')
    print(pd.DataFrame(paired).to_string(index=False),flush=True)

if __name__=='__main__':main()
