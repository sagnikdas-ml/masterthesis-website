import sys,json,os
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
import joblib
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.ensemble import RandomForestClassifier
from bnrouter.research import CROSS
from bnrouter.classifier_sweep import FEATURES
DEPTHS=[1,2,3,4,5,6,8,10,12]
CUTS=[.3,.35,.4,.45,.5,.55,.6,.65,.7,None]

def route(pack,g):
    model=pack['estimator'];X=g[pack['features']].fillna(pd.Series(pack['medians'])).to_numpy(float)
    if pack['method']=='pareto_tree':return model.predict(X)==1
    cut=pack['cut'];p=model.predict_proba(X)[:,list(model.classes_).index(1)]
    chosen=np.zeros(len(g),bool) if cut is None else p>cut
    if pack['agreement_guard']:chosen &= g.agree.eq(0).to_numpy()
    return chosen

def fit(method,cols,g,guard):
    tr=g[g.split.eq('train')];med=tr[cols].median().fillna(0).to_dict();train=tr[tr.dp.ne(tr.mt)];v=g[g.split.eq('val')]
    X=train[cols].fillna(pd.Series(med)).to_numpy(float);y=train.mt.astype(int)
    assert set(y)=={0,1}
    pack={'method':method,'features':cols,'medians':med,'agreement_guard':guard}
    candidates=[];models={}
    if method=='pareto_tree':
        for depth in DEPTHS:
            fitted=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=20,random_state=0).fit(X,y)
            pack['estimator']=fitted;correct=int(np.where(route(pack,v),v.mt,v.dp).sum());models[depth]=fitted
            candidates.append({'max_depth':depth,'leaves':fitted.get_n_leaves(),'validation_correct':correct})
        frontier=[c for c in candidates if not any(o['validation_correct']>=c['validation_correct'] and o['leaves']<=c['leaves'] and (o['validation_correct']>c['validation_correct'] or o['leaves']<c['leaves']) for o in candidates)]
        a=[c['validation_correct'] for c in frontier];s=[c['leaves'] for c in frontier]
        for c in candidates:
            c['pareto']=c in frontier;c['ideal_distance_squared']=((max(a)-c['validation_correct'])/max(1,max(a)-min(a)))**2+((c['leaves']-min(s))/max(1,max(s)-min(s)))**2
        chosen=min(frontier,key=lambda c:(c['ideal_distance_squared'],c['leaves'],c['max_depth']))
        pack['estimator']=models[chosen['max_depth']];pack['max_depth']=chosen['max_depth']
    else:
        pack['estimator']=RandomForestClassifier(n_estimators=300,min_samples_leaf=60,random_state=0,n_jobs=4).fit(X,y)
        for cut in CUTS:
            pack['cut']=cut;candidates.append({'cut':cut,'validation_correct':int(np.where(route(pack,v),v.mt,v.dp).sum())})
        chosen=max(candidates,key=lambda c:c['validation_correct']);pack['cut']=chosen['cut']
    pack['candidate_search']=candidates;pack['validation_accuracy']=100*chosen['validation_correct']/len(v)
    return pack

def main():
    complexity=HERE/'02_prompt_complexity/results_v2/source_features.csv'
    assert (complexity.parent/'COMPLETE').exists() and (HERE/'03_translation_fidelity/results/COMPLETE').exists()
    out=begin('04_feature_ablations',[PARENT/'population_features.csv',complexity,BT/'backtranslation_features.csv'],result_dir='results_v2')
    d=data().merge(pd.read_csv(complexity),on='item_key',validate='many_to_one')
    c=[x for x in d if x.startswith('c_')];art=[x for x in d if x.startswith(('x_','a_'))]
    b=pd.read_csv(BT/'backtranslation_features.csv');bc=[x for x in b if x.startswith('bt_')]
    sampled=d.merge(b,on='item_key',validate='many_to_one');assert len(sampled)==6000
    scopes={'population':d,'bt_sample':sampled};selected={};packs={};lookup={};val_predictions={}
    checkpoints=out/'checkpoints';checkpoints.mkdir(exist_ok=True)
    forbidden={'dp','mt','gold','delta','harm','rescue','split','source_sha256','model','benchmark','item_key'}
    config={'scopes':['population','bt_sample'],'methods':['pareto_tree','random_forest'],'population_arms':['complexity_only','model_signals','model_signals_complexity','model_signals_artifacts','combined'],'sample_arms':['combined','combined_bt'],'validation_only_removals':['model_signals','complexity','artifacts','backtranslation'],'source_only_RF_guard':False,'other_RF_guard':'own DP/MTBP answer disagreement; requires both outputs','bootstrap':5000,'seed':SEED,'Holm_family':'all primary test arm-vs-DP and predefined feature-addition comparisons, across both models and scopes'}
    protocol=out/'protocol.json'
    if protocol.exists():assert json.loads(protocol.read_text())==config
    else:dump(protocol,config)
    for scope,frame in scopes.items():
      for model,g in frame.groupby('model'):
       for method in ['pareto_tree','random_forest']:
        base=list(CROSS) if method=='random_forest' else list(FEATURES)+['s_log_chars']
        arms={'complexity_only':c,'model_signals':base,'model_signals_complexity':base+c,'model_signals_artifacts':base+art,'combined':base+c+art} if scope=='population' else {'combined':base+c+art,'combined_bt':base+c+art+bc}
        extra={'remove_model_signals':c+art} if scope=='population' else {'remove_model_signals':c+art+bc,'remove_complexity':base+art+bc,'remove_artifacts':base+c+bc}
        for arm,cols in {**arms,**extra}.items():
            cols=list(dict.fromkeys(cols));assert not forbidden&set(cols)
            assert all(x.startswith(('c_','x_','a_','bt_')) or x in base for x in cols)
            key='/'.join([scope,model,method,arm]);path=checkpoints/(key.replace('/','__')+'.joblib')
            guard=method=='random_forest' and arm not in ['complexity_only','remove_model_signals']
            print('Select',key,flush=True)
            if path.exists():pack=joblib.load(path)
            else:
                pack=fit(method,cols,g,guard);joblib.dump(pack,path)
            assert pack['features']==cols and pack['agreement_guard']==guard
            packs[key]=pack;lookup[key]=(g,arm in arms)
            selected[key]={k:v for k,v in pack.items() if k!='estimator'}
            val=g[g.split.eq('val')];r=route(pack,val);correct=np.where(r,val.mt,val.dp)
            assert np.isclose(correct.mean()*100,pack['validation_accuracy'])
            if scope=='population' and arm=='model_signals':
                reference=json.loads((PARENT/'selected_on_validation.json').read_text())['selected'][model][method]['model_signals']
                assert np.isclose(pack['validation_accuracy'],reference['validation_accuracy']), 'Reference reproduction failed'
                if method=='pareto_tree': assert pack['max_depth']==reference['max_depth']
                else: assert pack['cut']==reference['cut']
            val_predictions[key]=correct
            if method=='pareto_tree':
                (out/(key.replace('/','__')+'.txt')).write_text(export_text(pack['estimator'],feature_names=cols,decimals=12))
    freeze=out/'selected_on_validation.json'
    if freeze.exists():assert json.loads(freeze.read_text())['selected']==selected
    else:dump(freeze,{'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'selected':selected})
    frozen_hash=sha(freeze)
    valrows=[]
    for scope,frame in scopes.items():
      for model,g in frame.groupby('model'):
       for method in ['pareto_tree','random_forest']:
        prefix='/'.join([scope,model,method])+'/'
        full='combined' if scope=='population' else 'combined_bt';baseline=val_predictions[prefix+full]
        removals={'model_signals':'remove_model_signals','complexity':'model_signals_artifacts','artifacts':'model_signals_complexity'} if scope=='population' else {'model_signals':'remove_model_signals','complexity':'remove_complexity','artifacts':'remove_artifacts','backtranslation':'combined'}
        v=g[g.split.eq('val')]
        for group,arm in removals.items():
            valrows.append({'scope':scope,'model':model,'router':method,'removed_family':group,**paired(baseline,val_predictions[prefix+arm],v.source_sha256)})
    pd.DataFrame(valrows).to_csv(out/'validation_removals.csv',index=False)
    predpath=out/'test_predictions.csv'
    if not predpath.exists():
        predictions=[]
        for key,pack in packs.items():
            g,score_test=lookup[key]
            if not score_test:continue
            scope,model,method,arm=key.split('/');t=g[g.split.eq('test')];r=route(pack,t)
            q=t[['item_key','source_sha256','benchmark','dp','mt']].copy()
            q=q.assign(scope=scope,model=model,router=method,arm=arm,route_MTBP=r,correct=np.where(r,t.mt,t.dp))
            predictions.append(q)
        pd.concat(predictions).to_csv(out/'test_predictions.tmp.csv',index=False)
        (out/'test_predictions.tmp.csv').replace(predpath)
    pred=pd.read_csv(predpath);rows=[];pairs=[];subgroups=[]
    for (scope,model,method,arm),g in pred.groupby(['scope','model','router','arm']):
        rows.append({'scope':scope,'model':model,'router':method,'arm':arm,'comparison':'vs_DP',**paired(g.dp,g.correct,g.source_sha256),'MTBP_route':100*g.route_MTBP.mean(),'oracle_gain':100*(np.maximum(g.dp,g.mt)-g.dp).mean()})
        for benchmark,h in g.groupby('benchmark'):
            subgroups.append({'scope':scope,'model':model,'router':method,'arm':arm,'benchmark':benchmark,**paired(h.dp,h.correct,h.source_sha256)})
    for (scope,model,method),g in pred.groupby(['scope','model','router']):
        comparisons=[('model_signals','complexity_only'),('model_signals','model_signals_complexity'),('model_signals','model_signals_artifacts'),('model_signals','combined'),('model_signals_complexity','combined'),('model_signals_artifacts','combined')] if scope=='population' else [('combined','combined_bt')]
        for before,after in comparisons:
            a=g[g.arm.eq(before)].set_index('item_key').sort_index();b=g[g.arm.eq(after)].set_index('item_key').sort_index();assert a.index.equals(b.index)
            pairs.append({'scope':scope,'model':model,'router':method,'arm':after,'comparison':'vs_'+before,**paired(a.correct,b.correct,a.source_sha256)})
    alltests=holm(pd.DataFrame(rows+pairs));alltests.to_csv(out/'primary_comparisons.csv',index=False)
    alltests[alltests.comparison.eq('vs_DP')].to_csv(out/'results.csv',index=False)
    pd.DataFrame(subgroups).to_csv(out/'benchmark_results.csv',index=False)
    assert sha(freeze)==frozen_hash
    dump(out/'evaluation_provenance.json',{'frozen_sha256':frozen_hash,'predictions_sha256':sha(predpath),'Holm_tests':len(alltests),'independent_pairs':bool(alltests.p_exact.notna().all()),'source_only_rule':'complexity_only uses c_* and no agreement guard; all other acquisition costs documented'})
    finish(out)
if __name__=='__main__':main()
