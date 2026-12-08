import hashlib,importlib.util,json,os,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'bn-translation-router/src'))
sys.path.insert(0,str(ROOT/'router-experiments/artifact-informed-20261027'))
from bnrouter.backtranslate import RoundTripTranslator
from bnrouter.research_features import body,question_options
from bnrouter.text import normalise
from bnrouter.signals import backtranslation_signals
from bnrouter.research import bootstrap_mean
from features import artifact_features
PARENT=ROOT/'router-experiments/artifact-informed-20261027/results'
OUT=HERE/'results'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def records(path):
    if not path.exists():return []
    return [json.loads(line) for line in path.open() if line.strip()]


def main():
    if not os.environ.get('SLURM_JOB_ID'):raise SystemExit('Use Slurm.')
    assert (PARENT/'COMPLETE').exists(),'Finish richer-artifact experiment first.'
    OUT.mkdir(exist_ok=True)
    if (OUT/'COMPLETE').exists():return
    if (OUT/'selected_on_validation.json').exists():raise SystemExit('Frozen evaluation exists; do not rescore.')
    data=pd.read_csv(PARENT/'population_features.csv')
    sample_plan = {'train': 1500, 'val': 750, 'test': 750}
    representative = data[data.model.eq('gemma4-12b')]
    sampled = []
    quota_rows = []
    for split, target in sample_plan.items():
        groups = {b: g for b, g in representative[representative.split.eq(split)].groupby('benchmark')}
        quotas = {b: min(50, len(g)) for b, g in groups.items()}
        while sum(quotas.values()) < target:
            capacities = {b: len(groups[b])-quotas[b] for b in groups}
            remaining = target-sum(quotas.values())
            total_capacity = sum(capacities.values())
            assert total_capacity >= remaining
            additions = {b: min(capacities[b], int(remaining*capacities[b]/total_capacity)) for b in groups}
            if not sum(additions.values()):
                b = max(capacities, key=lambda k: (capacities[k], k))
                additions[b] = 1
            for b, count in additions.items(): quotas[b] += count
        for b, group in groups.items():
            sampled.append(group.sort_values('item_key').sample(quotas[b], random_state=20261028))
            quota_rows.append({'split': split, 'benchmark': b, 'population_n': len(group), 'sample_n': quotas[b]})
    sample = pd.concat(sampled, ignore_index=True)
    assert len(sample) == 3000 and sample.item_key.is_unique
    sample[['item_key', 'split', 'benchmark', 'source_sha256']].to_csv(OUT/'sample_manifest.csv', index=False)
    pd.DataFrame(quota_rows).to_csv(OUT/'sample_quotas.csv', index=False)
    data = data[data.item_key.isin(sample.item_key)].copy()
    for model, group in data.groupby('model'):
        assert set(group.item_key) == set(sample.item_key)
        assert group.groupby('split').size().to_dict() == sample_plan
    (OUT/'sampling_plan.json').write_text(json.dumps({'seed': 20261028, 'n': 3000, 'split_sizes': sample_plan,
        'stratification': 'Existing split and benchmark; at least 50 per benchmark/split, remainder proportional to available rows.',
        'selection_inputs': ['item_key', 'split', 'benchmark'],
        'estimand': 'Accuracy on this stratified sample, not a population-weighted estimate.'}, indent=2))
    inp=pd.read_csv(ROOT/'bn-translation-router/runs/v2_population/input.csv',keep_default_na=False)
    inp=inp[inp.item_key.isin(data.item_key)].copy()
    inp['source_bn']=inp.direct_prompt.map(body);inp['en_text']=inp.mt_prompt.map(body)
    inp=inp[['item_key','source_bn','en_text']].sort_values('item_key')
    inp.to_csv(OUT/'input.csv',index=False)
    current=inp.set_index('item_key')
    cache={}
    for folder in [ROOT/'bn-translation-router/runs/bt_v2',ROOT/'bn-translation-router/runs/bt_main_n1600_seed20261022',ROOT/'rq2-translation-artifacts/08_backtranslation']:
        if not (folder/'input.csv').exists():continue
        previous=pd.read_csv(folder/'input.csv',keep_default_na=False).drop_duplicates('item_key').set_index('item_key')
        for row in records(folder/'backtranslation.jsonl')+records(folder/'results/backtranslation.jsonl'):
            key=row['item_key']
            if key not in current.index or key not in previous.index:continue
            if row.get('error') or row.get('truncated') or not row.get('bt_text','').strip():continue
            if all(normalise(body(previous.loc[key,c]))==normalise(current.loc[key,c]) for c in ['source_bn','en_text']):
                cache[key]={**row,'cache_source':str(folder.relative_to(ROOT))}
    output=OUT/'backtranslation.jsonl'
    done={r['item_key']:r for r in records(output)}
    with output.open('a') as stream:
        for key,row in cache.items():
            if key not in done:
                stream.write(json.dumps(row,ensure_ascii=False)+'\n');done[key]=row
    pending=inp[~inp.item_key.isin(done)]
    (OUT/'generation_status.json').write_text(json.dumps({'total':len(inp),'cached':len(done),'remaining_at_start':len(pending),'job_id':os.environ['SLURM_JOB_ID']},indent=2))
    print('Back-translation',len(inp),'items;',len(done),'cached;',len(pending),'remaining',flush=True)
    if len(pending):
        translator=RoundTripTranslator(device='cuda',max_new_tokens=1024)
        with output.open('a') as stream:
            for start in range(0,len(pending),8):
                chunk=pending.iloc[start:start+8]
                generated=translator.translate_batch(chunk.en_text.tolist())
                for key,row in zip(chunk.item_key,generated):
                    value={'item_key':key,**row};stream.write(json.dumps(value,ensure_ascii=False)+'\n');done[key]=value
                stream.flush()
                print('Generated',start+len(chunk),'/',len(pending),flush=True)
        del translator
        import gc,torch
        gc.collect();torch.cuda.empty_cache()
    features=[]
    for r in inp.itertuples():
        bt=done[r.item_key]
        valid=not bt.get('error') and not bt.get('truncated') and bool(bt.get('bt_text','').strip())
        if valid:
            signals=backtranslation_signals(r.source_bn,bt['bt_text'])
            a,_=question_options(r.source_bn);b,_=question_options(bt['bt_text'])
            stem=backtranslation_signals(a,b)
            signals.update({'bt_stem_'+k[3:]:v for k,v in stem.items()})
            signals['bt_word_recovery_ratio']=len(normalise(b).split())/max(len(normalise(a).split()),1)
        else:
            signals={k:np.nan for k in ['bt_chrf','bt_num_missing','bt_num_extra','bt_option_missing','bt_bn_residue','bt_stem_chrf','bt_stem_num_missing','bt_stem_num_extra','bt_stem_option_missing','bt_stem_bn_residue','bt_word_recovery_ratio']}
        features.append({'item_key':r.item_key,'bt_unavailable':int(not valid),'bt_truncated':int(bool(bt.get('truncated'))),**signals})
    features=pd.DataFrame(features);features.to_csv(OUT/'backtranslation_features.csv',index=False)
    data=data.merge(features,on='item_key',validate='many_to_one')
    btcols=[c for c in data if c.startswith('bt_')]
    parent_manifest=json.loads((PARENT/'manifest.json').read_text())
    old=load('bt_old',ROOT/'router-experiments/artifact-ablation-20261027/run.py')
    trees=load('bt_trees',ROOT/'router-experiments/pareto-tree-20261027/run.py')
    selected={};fitted=[];tests={};imputation={}
    for model,g in data.groupby('model'):
        g=g.assign(mt_ok=g.mt.astype(int),dp_ok=g.dp.astype(int))
        med=g[g.split.eq('train')][btcols].median().fillna(0)
        imputation[model]=med.to_dict();g[btcols]=g[btcols].fillna(med)
        train=g[g.split.eq('train')&g.dp.ne(g.mt)];val=g[g.split.eq('val')];tests[model]=g[g.split.eq('test')]
        selected[model]={}
        for method,sets in parent_manifest['feature_sets'].items():
            selected[model][method]={}
            base=sets['learned_content_loss']
            for arm,cols in [('without_backtranslation',base),('with_backtranslation',base+btcols)]:
                print('Selecting',model,method,arm,flush=True)
                fn=trees.fit_select if method=='pareto_tree' else old.fit_select
                chosen,route,explain=fn(method,cols,train,val)
                selected[model][method][arm]={**chosen,'features':cols};fitted.append((model,method,arm,route))
                (OUT/f'explain_{model}_{method}_{arm}.txt').write_text(explain['text']+'\n')
    freeze=OUT/'selected_on_validation.json';freeze.write_text(json.dumps({'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'selected':selected},indent=2))
    frozen_hash=sha(freeze)
    (OUT/'manifest.json').write_text(json.dumps({'job_id':os.environ['SLURM_JOB_ID'],'code_sha256':sha(Path(__file__)),'parent_manifest_sha256':sha(PARENT/'manifest.json'),'input_sha256':sha(OUT/'input.csv'),'backtranslation_sha256':sha(output),'imputation_train_only':imputation,'bt_features':btcols,'scope':'Matched 3000-item stratified sample, richer artifact+detector base, add actual back-translation. Errors/capped outputs marked unavailable; values imputed from training only.','test_status':'Exploratory; frozen before test scoring.'},indent=2))
    results=[];preds=[];corrects={}
    for model,method,arm,fn in fitted:
        t=tests[model];route=np.asarray(fn(t),bool);correct=np.where(route,t.mt_ok,t.dp_ok);corrects[model,method,arm]=correct
        gain=100*(correct-t.dp_ok.to_numpy());lo,hi=bootstrap_mean(gain)
        results.append({'model':model,'method':method,'features':arm,'n':len(t),'DP':100*t.dp_ok.mean(),'router':100*correct.mean(),'gain_pp':gain.mean(),'ci_low':lo,'ci_high':hi,'MT_route_share':100*route.mean()})
        preds.append(pd.DataFrame({'model':model,'method':method,'features':arm,'item_key':t.item_key.to_numpy(),'correct':correct,'route_mt':route}))
    paired=[]
    for model in tests:
        for method in parent_manifest['feature_sets']:
            before=corrects[model,method,'without_backtranslation'];after=corrects[model,method,'with_backtranslation'];delta=100*(after-before);lo,hi=bootstrap_mean(delta)
            paired.append({'model':model,'method':method,'n':len(before),'without_backtranslation':100*before.mean(),'with_backtranslation':100*after.mean(),'gain_pp':delta.mean(),'ci_low':lo,'ci_high':hi})
    assert sha(freeze)==frozen_hash
    pd.DataFrame(results).to_csv(OUT/'results.csv',index=False);pd.DataFrame(paired).to_csv(OUT/'paired_comparison.csv',index=False);pd.concat(preds).to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame([{'n':len(features),'valid':int(features.bt_unavailable.eq(0).sum()),'unavailable':int(features.bt_unavailable.sum()),'truncated':int(features.bt_truncated.sum())}]).to_csv(OUT/'coverage.csv',index=False)
    (OUT/'COMPLETE').write_text('Frozen selection SHA256: '+frozen_hash+'\n')
    print(pd.DataFrame(paired).to_string(index=False),flush=True)

if __name__=='__main__':main()
