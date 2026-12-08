import sys,importlib.util,json,os
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];LING=ROOT/'router-experiments/linguistic-investigation-20261029'
sys.path.insert(0,str(LING))
from common import data, dump, sha, paired, holm, BT, np, pd, binomtest
import joblib
from bnrouter.research import CROSS
from bnrouter.classifier_sweep import FEATURES
spec=importlib.util.spec_from_file_location('frozen_methods',LING/'04_feature_ablations/run.py');methods=importlib.util.module_from_spec(spec);spec.loader.exec_module(methods)

def main():
    assert os.environ.get('SLURM_JOB_ID') and (HERE/'features/COMPLETE').exists()
    out=HERE/'results';out.mkdir(exist_ok=True)
    if (out/'COMPLETE').exists():raise SystemExit('Already complete')
    d=data().merge(pd.read_csv(LING/'02_prompt_complexity/results_v2/source_features.csv'),on='item_key',validate='many_to_one').merge(pd.read_csv(HERE/'features/nlp_features.csv'),on='item_key',validate='many_to_one')
    sample=d.merge(pd.read_csv(BT/'backtranslation_features.csv'),on='item_key',validate='many_to_one').merge(pd.read_csv(HERE/'features/roundtrip_nlp.csv'),on='item_key',validate='many_to_one')
    c=[x for x in d if x.startswith('c_')];a=[x for x in d if x.startswith(('x_','a_'))];n=[x for x in d if x.startswith('n_')];bt=[x for x in sample if x.startswith('bt_')];nb=[x for x in sample if x.startswith('nb_')]
    checked=sample.copy();bad=checked.nb_usable.eq(0)
    checked.loc[bad,[x for x in bt if x not in ['bt_unavailable','bt_truncated']]]=np.nan
    checked.loc[bad,'bt_unavailable']=1
    dump(out/'protocol.json',{'arms_population':['existing_features','plus_NLP'],'arms_sample':['raw_BT','raw_BT_plus_NLP','checked_BT','checked_BT_plus_NLP'],'selection':'Same frozen-method search; all configurations frozen together before test','bootstrap':5000,'missingness':'language/empty-stem gate uses script fraction .5 and generation status; affected lexical BT features imputed using training medians only','scope':'Exploratory reused test; heuristic NLP measurements do not replace human validation'})
    selected={};fitted={};frames={};checkpoints=out/'checkpoints';checkpoints.mkdir(exist_ok=True)
    for scope,frame in [('population',d),('bt_sample',sample)]:
      for model,g in frame.groupby('model'):
       for method in ['pareto_tree','random_forest']:
        base=(list(CROSS) if method=='random_forest' else list(FEATURES)+['s_log_chars'])+c+a
        arms={'existing_features':base,'plus_NLP':base+n} if scope=='population' else {'raw_BT':base+bt,'raw_BT_plus_NLP':base+bt+n+nb,'checked_BT':base+bt,'checked_BT_plus_NLP':base+bt+n+nb}
        for arm,cols in arms.items():
            cols=list(dict.fromkeys(cols));assert not set(cols)&{'dp','mt','gold','delta','harm','rescue','item_key','split'}
            actual=checked[checked.model.eq(model)] if arm.startswith('checked_') else g
            key='/'.join([scope,model,method,arm]);path=checkpoints/(key.replace('/','__')+'.joblib')
            print('Select',key,flush=True)
            if path.exists():pack=joblib.load(path)
            else:pack=methods.fit(method,cols,actual,method=='random_forest');joblib.dump(pack,path)
            fitted[key]=pack;frames[key]=actual;selected[key]={k:v for k,v in pack.items() if k!='estimator'}
            if arm in ['existing_features','raw_BT']:
                prevkey='/'.join([scope,model,method,'combined' if scope=='population' else 'combined_bt'])
                reference=json.loads((LING/'04_feature_ablations/results_v2/selected_on_validation.json').read_text())['selected'][prevkey]
                assert np.isclose(pack['validation_accuracy'],reference['validation_accuracy'])
    freeze=out/'selected_on_validation.json'
    if freeze.exists():assert json.loads(freeze.read_text())['selected']==selected
    else:dump(freeze,{'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'selected':selected})
    frozen=sha(freeze);predpath=out/'predictions.csv'
    if not predpath.exists():
        chunks=[]
        for key,pack in fitted.items():
            scope,model,method,arm=key.split('/');t=frames[key];t=t[t.split.eq('test')];r=methods.route(pack,t)
            q=t[['item_key','source_sha256','benchmark','dp','mt']].copy();q=q.assign(scope=scope,model=model,router=method,arm=arm,route_MTBP=r,correct=np.where(r,t.mt,t.dp));chunks.append(q)
        pd.concat(chunks).to_csv(out/'predictions.tmp.csv',index=False);(out/'predictions.tmp.csv').replace(predpath)
    p=pd.read_csv(predpath);rows=[];comparisons=[]
    for (scope,model,router,arm),g in p.groupby(['scope','model','router','arm']):
        rows.append({'scope':scope,'model':model,'router':router,'arm':arm,**paired(g.dp,g.correct,g.source_sha256),'MTBP_route':100*g.route_MTBP.mean()})
    for (scope,model,router),g in p.groupby(['scope','model','router']):
        pairs=[('existing_features','plus_NLP')] if scope=='population' else [('raw_BT','raw_BT_plus_NLP'),('raw_BT','checked_BT'),('raw_BT','checked_BT_plus_NLP'),('checked_BT','checked_BT_plus_NLP')]
        for before,after in pairs:
            x=g[g.arm.eq(before)].set_index('item_key').sort_index();y=g[g.arm.eq(after)].set_index('item_key').sort_index();assert x.index.equals(y.index)
            z=y.assign(before=x.correct).reset_index().sort_values('item_key').drop_duplicates('source_sha256');delta=z.correct-z.before;helped=int((delta>0).sum());harmed=int((delta<0).sum())
            comparisons.append({'scope':scope,'model':model,'router':router,'before':before,'after':after,**paired(x.correct,y.correct,y.source_sha256),'p_exact_unique_source':float(binomtest(helped,helped+harmed,.5).pvalue) if helped+harmed else 1.,'unique_source_test_n':len(z)})
    results=pd.DataFrame(rows);comp=pd.DataFrame(comparisons)
    adjusted=holm(comp.rename(columns={'p_exact':'p_exact_item','p_exact_unique_source':'p_exact'})).rename(columns={'p_exact':'p_exact_unique_source','p_holm':'p_holm_unique_source'})
    results.to_csv(out/'results.csv',index=False);adjusted.to_csv(out/'paired_comparisons.csv',index=False)
    assert sha(freeze)==frozen
    dump(out/'manifest.json',{'job_id':os.environ['SLURM_JOB_ID'],'selection_sha256':frozen,'predictions_sha256':sha(predpath),'code_sha256':sha(Path(__file__)),'feature_code_sha256':sha(HERE/'features.py'),'comparisons':len(comp),'test_configs':len(results)})
    display=results.sort_values(['router','model','scope','arm'])[['router','model','scope','arm','n','baseline','accuracy','gain_pp','ci_low','ci_high','MTBP_route']].round(3)
    report='# NLP diagnostics without LLM judging\n\nNumeric sequences, per-option quantities, negation counts, Roman reference markers, round-trip token overlap and option similarity are heuristic measurements, not semantic gold labels. Existing human review remains independent.\n\n'+display.to_markdown(index=False)+'\n\n## Paired feature effects\n\n'+adjusted.round(4).to_markdown(index=False)+'\n\nIntervals use 5,000 source-grouped bootstrap draws; exact McNemar sensitivity selects the first item per source, with Holm adjustment across the 20 planned feature comparisons. All results are exploratory. Synthetic perturbation checks validate narrow rule behavior, not natural-error detection accuracy.\n'
    (out/'report.md').write_text(report)
    import nbformat
    from nbclient import NotebookClient
    path=ROOT/'experiment_results_fulldata.ipynb';book=nbformat.read(path,as_version=4);prefix='nlp-no-judge-';book.cells=[x for x in book.cells if not x.id.startswith(prefix) and x.id!='nlp-job-status']
    md=nbformat.v4.new_markdown_cell('### NLP feature checks and routing effects');md.id=prefix+'heading'
    code=nbformat.v4.new_code_cell((HERE/'notebook_table.py').read_text());code.id=prefix+'table'
    temp=nbformat.v4.new_notebook(cells=[code]);NotebookClient(temp,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute();book.cells.extend([md,temp.cells[0]]);nbformat.write(book,path)
    (out/'COMPLETE').write_text('NLP comparisons complete; no LLM judge or new generation.\n')
if __name__=='__main__':main()
