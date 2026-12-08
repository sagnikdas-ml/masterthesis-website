import sys,json,shutil,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
import joblib
import nbformat
from nbclient import NotebookClient
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

A=HERE/'04_feature_ablations/results_v2'

def display_table(results):
    q=results.sort_values(['router','model','scope','arm']).copy()
    result=pd.DataFrame({'Router':q.router.map({'pareto_tree':'Decision tree','random_forest':'Random forest'}),'Model':q.model,'Population':q.scope,'Features':q.arm,'DP (%)':q.baseline.round(2),'Router (%)':q.accuracy.round(2),'Gain (pp)':q.gain_pp.round(2),'95% CI':[f'[{a:+.2f}, {b:+.2f}]' for a,b in zip(q.ci_low,q.ci_high)],'Oracle gain (pp)':q.oracle_gain.round(2),'MTBP route (%)':q.MTBP_route.round(2),'test n':q.n})
    return result

def feature_summary(path,features):
    f=pd.read_csv(path);f=f[f.benchmark.eq('ALL')&f.feature.isin(features)&f.bin.ne('missing')].copy();f['bin']=f.bin.astype(int)
    bins=json.loads((path.parent/'training_bins.json').read_text());rows=[]
    def label(cuts,i):
        low='−∞' if i==0 else f'{cuts[i-1]:.3g}'
        high='+∞' if i==len(cuts) else f'{cuts[i]:.3g}'
        return f'({low}, {high}]'
    for (model,feature),g in f.groupby(['model','feature']):
        g=g.sort_values('bin');low=g.iloc[0];high=g.iloc[-1];cuts=bins[model+'/'+feature]
        rows.append({'Model':model,'Feature':feature,'Lower bin':label(cuts,int(low.bin)),'n lower':int(low.n),'MTBP−DP lower [CI]':f'{low.gain_pp:+.2f} [{low.ci_low:+.2f}, {low.ci_high:+.2f}]','Upper bin':label(cuts,int(high.bin)),'n upper':int(high.n),'MTBP−DP upper [CI]':f'{high.gain_pp:+.2f} [{high.ci_low:+.2f}, {high.ci_high:+.2f}]'})
    return pd.DataFrame(rows)

def significance_sensitivity(out):
    pred=pd.read_csv(A/'test_predictions.csv');tests=pd.read_csv(A/'primary_comparisons.csv');extra=[]
    for r in tests.itertuples():
        q=pred[pred.scope.eq(r.scope)&pred.model.eq(r.model)&pred.router.eq(r.router)]
        after=q[q.arm.eq(r.arm)].set_index('item_key').sort_index()
        before=after.dp if r.comparison=='vs_DP' else q[q.arm.eq(r.comparison[3:])].set_index('item_key').sort_index().correct
        assert after.index.equals(before.index)
        joined=after.assign(before=before).reset_index().sort_values('item_key').drop_duplicates('source_sha256')
        delta=joined.correct-joined.before;h=int((delta>0).sum());bad=int((delta<0).sum())
        extra.append({'p_exact':float(binomtest(h,h+bad,.5).pvalue) if h+bad else 1.,'mcnemar_n':len(joined),'mcnemar_rescues':h,'mcnemar_harms':bad})
    e=holm(pd.DataFrame(extra)).rename(columns={'p_exact':'p_exact_unique_source','p_holm':'p_holm_unique_source'})
    tests=pd.concat([tests.reset_index(drop=True),e],axis=1)
    tests.to_csv(out/'primary_comparisons_with_sensitivity.csv',index=False)
    return tests

def main():
    for stage,folder in [('01_tree_decisions','results'),('02_prompt_complexity','results_v2'),('03_translation_fidelity','results'),('04_feature_ablations','results_v2')]:assert (HERE/stage/folder/'COMPLETE').exists()
    out=begin('05_interpretation',[A/'test_predictions.csv',A/'selected_on_validation.json',HERE/'assistant_inspection.json'])
    spec=importlib.util.spec_from_file_location('quality',HERE/'03_translation_fidelity/quality_audit.py');quality=importlib.util.module_from_spec(spec);spec.loader.exec_module(quality);quality.main()
    quality_summary=json.loads((HERE/'03_translation_fidelity/results/script_quality_summary.json').read_text())
    stats=significance_sensitivity(out)
    results=pd.read_csv(A/'results.csv');table=display_table(results);table.to_csv(out/'router_table.csv',index=False)
    complexity=feature_summary(HERE/'02_prompt_complexity/results_v2/validation_associations.csv',['c_stem_words','c_option_overlap_max','c_stem_number_count','c_negation_count','c_conditional_count'])
    fidelity=feature_summary(HERE/'03_translation_fidelity/results/validation_associations.csv',['bt_stem_chrf','a_number_loss_fraction','x_negation_missing'])
    complexity.to_csv(out/'complexity_table.csv',index=False);fidelity.to_csv(out/'fidelity_table.csv',index=False)
    figures=out/'figures';figures.mkdir(exist_ok=True)
    for p in (INTERP/'layer_analysis').glob('*_layers.*'):shutil.copyfile(p,figures/p.name)
    splitrows=[]
    for p in (A/'checkpoints').glob('*pareto_tree*combined*.joblib'):
        pack=joblib.load(p);t=pack['estimator'];cols=pack['features'];tag=p.stem
        fig,ax=plt.subplots(figsize=(max(10,t.get_n_leaves()*2.5),max(5,t.get_depth()*2.5)))
        plot_tree(t,feature_names=cols,class_names=['DP','MTBP'],filled=True,precision=6,ax=ax)
        ax.set_title(tag+'\nTraining counts: only cases where DP/MTBP correctness differs')
        fig.savefig(figures/(tag+'.pdf'),bbox_inches='tight');plt.close(fig)
        for node in range(t.tree_.node_count):
            j=t.tree_.feature[node]
            splitrows.append({'configuration':tag,'node':node,'feature':cols[j] if j>=0 else 'leaf','threshold':float(t.tree_.threshold[node]),'training_n':int(t.tree_.n_node_samples[node]),'DP_training_share':float(t.tree_.value[node,0,0]),'MTBP_training_share':float(t.tree_.value[node,0,1])})
    pd.DataFrame(splitrows).to_csv(out/'new_tree_nodes.csv',index=False)
    notes=json.loads((HERE/'assistant_inspection.json').read_text())
    raw=json.loads((HERE/'01_tree_decisions/results/cases.json').read_text())+json.loads((HERE/'03_translation_fidelity/results/validation_cases.json').read_text())
    case_text=['# Manually inspected examples','Assistant observations are exploratory, not independent human labels. Examples were selected on validation, not test.']
    for note in notes:
        matches=[x for x in raw if x['item_key']==note['item_key']];case=next((x for x in matches if 'backtranslation' in x),matches[0])
        case_text.extend([f"\n## {note['item_key']} — {note['category']}",note['observation'],f"\nSource:\n\n{case['source']}",f"\nMTBP text:\n\n{case['translation']}"])
        if 'backtranslation' in case:case_text.append('\nRound trip:\n\n'+case['backtranslation'])
        for x in matches:
            if 'path' in x:case_text.append(f"\n{x['model']} tree selects {x['route']}: `"+json.dumps(x['path'],ensure_ascii=False)+'`')
            if 'component_paths' in x:case_text.append(f"\n{x['model']} forest selects {x['route']}; mean={x['probability']:.9f}, cutoff={x['cutoff']}, agreement guard={x['agreement_guard_passed']}.\n\n```json\n"+json.dumps(x['component_paths'],indent=2)+'\n```')
    (out/'casebook.md').write_text('\n\n'.join(case_text)+'\n')
    assert len(results)==28 and len(stats)==56
    assert (results.rescues-results.harms).equals(((results.gain_pp*results.n/100).round()).astype(int))
    for model,g in results[results.scope.eq('population')&results.router.eq('pareto_tree')&results.arm.ne('complexity_only')].groupby('model'):assert g.accuracy.nunique()==1
    report=f'''# What the linguistic investigation establishes

The router selects the target model's DP or MTBP answer. These experiments describe predictive associations and exploratory reused-test comparisons; the inspected examples suggest mechanisms, not causal proof.

## Main findings

The selected full-population trees keep the same decisions when complexity and artifact features are added. Gemma switches when its DP confidence is below the learned threshold and the two models agree under MTBP; Qwen switches when the models disagree under DP. Source-only complexity does not establish a useful improvement over DP in this experiment.

For the random forest, compare each added-feature arm directly with model signals in the paired table, not by comparing separate confidence intervals. More available features did not produce monotonic improvements. Validation removal analyses are separately reported and were not used to select a new test winner.

## Why a linguistic explanation needs more than chrF

Of 3,000 round trips, {quality_summary['generation_valid']} passed the original generation checks, but {quality_summary['low_Bengali_BT_flag']} have a low Bengali-letter fraction despite a mostly Bengali source; {quality_summary['empty_parsed_BT_stems']} generation-valid outputs have no parsed question stem. These are diagnostic flags, not independent language annotations. In {quality_summary['MTBP_majority_Bengali_flag']} sampled MTBP stems, most letters are Bengali. MTBP names the prompting pipeline, not a guarantee that its generated text is English.

Direct reading found changed numerical ordering (45/23 becomes 0/1), dropped negation, changed option meanings, and missing i/ii/iii references. It also found preserved content with both routes wrong, and English round trips yielding very low Bengali chrF. See the casebook for exact spans, routes, and counterexamples. These observations motivate answer-relevant preservation measurements rather than treating every low similarity as content loss.

## Read a tree layer by layer

Start at the root and compare the observed feature to its full-precision threshold. Follow <= left and > right until a leaf returns DP or MTBP. Training shares describe only cases where exactly one route was correct; validation/test leaf accuracies include both-correct and both-wrong items. A training MTBP share is therefore not the probability of answering an arbitrary question correctly.

The original Gemma root checks DP confidence <= 0.9983469545841217. Its left child checks whether Gemma and Qwen agree under MTBP; only agreement switches to MTBP. The right child checks MTBP confidence, but both leaves choose DP. That second split changes probability values without changing deterministic decisions. Qwen's root checks DP agreement; disagreement switches to Qwen-MTBP. These are model-dependent rules, not linguistic laws.

For a forest, average the probabilities from all 300 trees, compare the mean with the frozen cutoff, then apply the answer-disagreement guard. A component path cannot explain the complete ensemble choice by itself. The casebook shows a Gemma failure with mean .703747 above .55 despite one component at .30, and a missed rescue with mean .464864 below .55 despite another component at .849462.

## Router comparison

{table.to_markdown(index=False)}

## Complexity measurements

Rows show MTBP minus DP in the lowest and highest occupied training-defined bins on validation; they do not estimate a causal feature effect or a direct upper-minus-lower contrast. Full intermediate bins and benchmark breakdowns remain available.

{complexity.to_markdown(index=False)}

## Fidelity measurements

{fidelity.to_markdown(index=False)}

## Uncertainty and significance

Accuracy intervals use 5,000 paired bootstrap replicates, resampling source groups together. The population test has 4,684 items but 4,681 unique sources, so ordinary item-independent McNemar p-values are withheld there. A separately labelled sensitivity analysis selects the lexicographically first item per source, without consulting outcomes, and reports exact McNemar p-values and Holm adjustment across all 56 predefined comparisons. Its p-values refer to that unique-source subset, whereas the accuracy intervals refer to all items. The 750-item sampled test already has unique sources. Confidence intervals are pointwise, not simultaneous. Validation associations/removals are exploratory and are not confirmatory tests.

## What to tell the professor

“We can explain the router exactly, but its current strongest signals are model confidence and agreement. Surface complexity and translation proxies do not reliably add routing value here. Reading failures reveals more specific candidates: preserving numerical order, logical polarity, option meaning, and references between statements and options. Back-translation itself can fail, so its similarity score must be validated before we interpret it as semantic damage.”

## Reproducibility and remaining work

Authoritative corrected outputs are `02_prompt_complexity/results_v2` and `04_feature_ablations/results_v2`. Original results are retained and superseded because the two-option instruction footer contaminated option-length measurements; the correction was chosen from text inspection before inspecting Stage 04 test outcomes. All corrected configurations were frozen before test routing. No test outcome is used as a model input.

Independent human annotation is still pending. The extended 200-item packets preserve blindness to model correctness and assistant notes. Human-validated omission/negation/relationship detection claims, controlled repairs, and a fresh independent confirmation are not completed by this automatic experiment.

[Inspected casebook](casebook.md) · [Paired tests and source sensitivity](primary_comparisons_with_sensitivity.csv) · [Full feature dictionary](../../feature_dictionary.md)
'''
    (out/'professor_report.md').write_text(report)
    notebook=ROOT/'experiment_results_fulldata.ipynb';nb=nbformat.read(notebook,as_version=4)
    prefix='linguistic-20261029-';nb.cells=[c for c in nb.cells if not c.id.startswith(prefix)]
    def code(name,files):
        source="from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display\n_ling_root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'experiment_results_fulldata.ipynb').exists())\n_ling_out = _ling_root / 'router-experiments/linguistic-investigation-20261029/05_interpretation/results'\n"
        source+='\n'.join(f"display(pd.read_csv(_ling_out / '{f}'))" for f in files)
        c=nbformat.v4.new_code_cell(source);c.id=prefix+name;return c
    rq2=nbformat.v4.new_markdown_cell('**Linguistic feature study:** training-defined complexity/fidelity bins compare DP with MTBP on validation; script failures and independent human labels remain separate.');rq2.id=prefix+'rq2-heading'
    rq3=nbformat.v4.new_markdown_cell('**Linguistic router ablations:** matched features, source-grouped 95% CIs, no rankings; [interpretation and significance](router-experiments/linguistic-investigation-20261029/05_interpretation/results/professor_report.md).');rq3.id=prefix+'rq3-heading'
    c2=code('rq2-table',['complexity_table.csv','fidelity_table.csv']);c3=code('rq3-table',['router_table.csv'])
    temp=nbformat.v4.new_notebook(cells=[c2,c3]);NotebookClient(temp,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    import re
    index=next((i for i,c in enumerate(nb.cells) if c.cell_type=='markdown' and re.search(r'^#{1,3}\s+RQ3\b',c.source,re.M)),len(nb.cells))
    nb.cells[index:index]=[rq2,temp.cells[0]];nb.cells.extend([rq3,temp.cells[1]])
    nbformat.validate(nb);nbformat.write(nb,notebook)
    dump(out/'checks.json',{'router_rows':len(results),'primary_comparisons':len(stats),'reviewed_examples':len(notes),'notebook_new_code_cells_executed':2,'all_tree_model_signal_arms_identical_accuracy':True,'no_new_model_fitting_or_test_routing':True})
    p=HERE/'progress.json';progress=json.loads(p.read_text())
    for name in progress['stages']:progress['stages'][name]['status']='complete'
    progress['stages']['05_interpretation']['job_id']=os.environ['SLURM_JOB_ID'];progress['independent_human_labels']='pending';dump(p,progress)
    finish(out)
if __name__=='__main__':main()
