import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.metrics import roc_auc_score
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'bn-translation-router/src'))
sys.path.insert(0,str(ROOT/'decision-tree-router'))
import data as D
from features import artifact_features


def prepare(out):
    pop=pd.read_csv(D.POPULATION).query("version == 'v3'")
    pop=pd.concat([D.clean_split(g) for _,g in pop.groupby('model')],ignore_index=True)
    inp=pd.read_csv(ROOT/'bn-translation-router/runs/v2_population/input.csv',keep_default_na=False)
    inp=inp[inp.item_key.isin(pop.item_key)].copy()
    assert inp.item_key.is_unique
    print('Building artifact features',len(inp),flush=True)
    f=pd.DataFrame([artifact_features(r.direct_prompt,r.mt_prompt) for r in inp.itertuples()])
    f.insert(0,'item_key',inp.item_key.to_numpy())
    f.to_csv(out/'observable_features.csv',index=False)
    cols=list(f.columns[1:])
    sample=pd.read_csv(ROOT/'rq2-translation-artifacts/sample/sample.csv',keep_default_na=False)
    train_keys=set.intersection(*(set(g[g.split.eq('train')].item_key) for _,g in pop.groupby('model')))
    sample=sample[sample.item_key.isin(train_keys)].copy()
    keys=set(sample.item_key)
    variants=[]
    for name in ['drop_10','drop_25']:
        d=pd.read_csv(ROOT/f'rq2-translation-artifacts/05_dropout/input_{name}.csv',keep_default_na=False)
        d=d[d.item_key.isin(keys)].assign(corrupted=1)
        variants.append(d)
    common=set(variants[0].item_key)&set(variants[1].item_key)
    sample=sample[sample.item_key.isin(common)]
    synthetic=pd.concat([sample.assign(corrupted=0),*[d[d.item_key.isin(common)] for d in variants]],ignore_index=True)
    key_hash=pop.drop_duplicates('item_key').set_index('item_key').source_sha256
    synthetic['source_hash']=synthetic.item_key.map(key_hash)
    sources=sorted(synthetic.source_hash.unique())
    rng=np.random.default_rng(0); rng.shuffle(sources)
    holdout=set(sources[:max(1,len(sources)//4)])
    is_holdout=synthetic.source_hash.isin(holdout).to_numpy()
    X=pd.DataFrame([artifact_features(r.direct_prompt,r.mt_prompt) for r in synthetic.itertuples()])[cols]
    y=synthetic.corrupted.to_numpy()
    detector=DecisionTreeClassifier(max_depth=3,min_samples_leaf=20,class_weight='balanced',random_state=0)
    detector.fit(X.loc[~is_holdout],y[~is_holdout])
    auc=roc_auc_score(y[is_holdout],detector.predict_proba(X.loc[is_holdout])[:,1])
    pd.DataFrame([{'detector':'synthetic_content_dropout','holdout_source_n':len(holdout),
                   'holdout_rows':int(is_holdout.sum()),'AUC':auc,'training_source_n':len(sources)-len(holdout)}]).to_csv(out/'detector_validation.csv',index=False)
    detector.fit(X,y)
    f['a_content_loss_probability']=detector.predict_proba(f[cols])[:,1]
    (out/'content_loss_detector.txt').write_text(export_text(detector,feature_names=cols,decimals=8,max_depth=20))
    (out/'detector_training_keys.json').write_text(json.dumps(sorted(common),indent=2))
    existing=[c for c in pop if c.startswith('x_')]
    enriched=pop.drop(columns=existing).merge(f,on='item_key',validate='many_to_one')
    calibration={}
    parts=[]
    for model,g in enriched.groupby('model'):
        med=g[g.split.eq('train')].groupby('benchmark')[['a_stem_log_char_ratio','a_stem_log_word_ratio']].median()
        calibration[model]=med.to_dict()
        for col in med:
            expected=g.benchmark.map(med[col])
            assert expected.notna().all()
            g[col+'_train_residual']=g[col]-expected
        parts.append(g)
    (out/'length_calibration.json').write_text(json.dumps(calibration,indent=2))
    enriched=pd.concat(parts,ignore_index=True)
    enriched.to_csv(out/'population_features.csv',index=False)
    print('Synthetic dropout holdout AUC',auc,flush=True)
    return enriched
