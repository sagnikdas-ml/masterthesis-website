import os,sys,json,hashlib,re
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(HERE))
from paired_statistics import paired,holm
OUT=HERE/'tables';OUT.mkdir(exist_ok=True)
M={'gemma4-12b':'Gemma 4 12B','qwen3-8b':'Qwen3 8B','gemma':'Gemma 4 12B','qwen':'Qwen3 8B','tiny-aya-fire':'Tiny Aya Fire','claude':'Claude Haiku 4.5'}
R={'pareto_tree':'Decision tree','random_forest':'Random forest'}
B={'belebele':'Belebele','bennumeval':'BenNumEval','bluck':'BLUCK','bnmmlu':'BnMMLU'}
CAT=[];INPUTS={}
def read(p,**kwargs):
 p=ROOT/p if not isinstance(p,Path) else p;INPUTS[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();return pd.read_csv(p,**kwargs)
def save(name,frame,title,note=''):
 frame.to_csv(OUT/(name+'.csv'),index=False);CAT.append({'name':name,'title':title,'note':note});return frame
def ci(g,l,h):return f'{g:+.2f} [{l:+.2f}, {h:+.2f}]'
def pstr(p):return '—' if pd.isna(p) else '<0.001' if p<.001 else f'{p:.3f}'
def groups(series):return series.astype(str).map(lambda s:hashlib.sha256(re.sub(r'\s+',' ',s).strip().encode()).hexdigest())
def truth(x):return x.astype(str).str.strip().str.lower().map({'true':True,'false':False,'1':True,'0':False})
def main():
 assert os.environ.get('SLURM_JOB_ID')
 test=paired([0,1],[0,1],['a','b'],['a','b']);assert test['gain']==test['lo']==test['hi']==0
 pop=read('router-experiments/artifact-informed-20261027/results/population_features.csv');unique=pop.drop_duplicates('item_key').set_index('item_key')
 scope=pd.DataFrame([
 ['RQ1','Full-benchmark DP/MTBP comparison','15 completed model × benchmark combinations','Claude–BnMMLU excluded in the pre-existing notebook scope'],
 ['RQ2','Controlled corruptions','750 clean training prompts; applicable subsets per manipulation','Paired intervention effects; symbols n=24'],
 ['RQ2','Human review','50 selected prompts: 20 train / 20 validation / 10 test','Reviewer 1 primary; selected sample, not population prevalence'],
 ['RQ2/RQ3','Round-trip sample','3,000: 1,500 train / 750 validation / 750 test','Stratified sample; not population-weighted'],
 ['RQ3','Router comparison','4,684 test items / 4,681 unique sources per model','Fixed source-disjoint splits; reused test is exploratory'],
 ],columns=['Question','Evidence','Population','Interpretation boundary'])
 save('00_scope',scope,'Evidence and evaluation populations')
 rq1=[];diagnostics=[]
 for model in ['gemma','qwen','tiny-aya-fire','claude']:
  for benchmark in B:
   directory=ROOT/'full_data_mt_model_trials/runs'/model/benchmark
   if model=='claude' and benchmark=='bnmmlu':continue
   meta=json.loads((directory/'metadata.json').read_text());assert meta['status']=='complete'
   cols={'direct_correct','sarvam_correct','translation_error','direct_error','sarvam_error','evaluation_valid','direct_prompt_bn','sample_id'}
   d=read(directory/'results.csv',usecols=lambda c:c in cols,keep_default_na=False,low_memory=False)
   before,after=truth(d.direct_correct),truth(d.sarvam_correct)
   valid=before.notna()&after.notna()
   for c in ['translation_error','direct_error','sarvam_error']:valid &= d[c].astype(str).str.strip().eq('')
   if 'evaluation_valid' in d:valid &= truth(d.evaluation_valid).fillna(False)
   q=d[valid];stat=paired(before[valid],after[valid],groups(q.direct_prompt_bn),q.sample_id)
   rq1.append({'Model':M[model],'Benchmark':B[benchmark],**stat,'excluded':int((~valid).sum())})
   diagnostics.append({'Model':M[model],'Benchmark':B[benchmark],'Rows':meta['rows'],'Contains Bengali':meta.get('translation_contains_bengali_rows',np.nan),'Blank translation':meta.get('translation_blank_rows',np.nan),'Translation errors':meta.get('translation_errors',np.nan)})
 x=holm(pd.DataFrame(rq1));x.to_csv(OUT/'rq1_statistics.csv',index=False)
 save('01_rq1',pd.DataFrame({'Model':x.Model,'Benchmark':x.Benchmark,'Paired n':x.n,'DP (%)':x.before.round(2),'MTBP (%)':x.after.round(2),'MTBP−DP (pp) [95% CI]':[ci(g,l,h) for g,l,h in zip(x.gain,x.lo,x.hi)],'Holm p (unique sources)':x.p_holm.map(pstr),'Excluded invalid/error pairs':x.excluded}), 'RQ1 — Does MTBP improve answering accuracy?','5,000 source-group bootstrap draws; exact McNemar sensitivity on one item/source; Holm across 15 comparisons.')
 save('02_rq1_translation',pd.DataFrame(diagnostics),'RQ1 — Translation-output coverage','Bengali characters can be valid names or untranslated content; these counts do not measure semantic fidelity.')
 sample=read('rq2-translation-artifacts/sample/sample.csv',keep_default_na=False).set_index('item_key');samplegroups=groups(sample.direct_prompt)
 variants={'01_numbers':['corrupt_number'],'02_symbols':['strip_symbols'],'03_length':['pad_1p5x','pad_2x'],'04_preamble':['preamble_meta'],'05_dropout':['drop_10','drop_25']}
 names={'corrupt_number':'Change one number','strip_symbols':'Remove mathematical symbols','pad_1p5x':'Pad prompt to 1.5× length','pad_2x':'Pad prompt to 2× length','preamble_meta':'Add translation commentary','drop_10':'Delete 10% of stem words','drop_25':'Delete 25% of stem words','direct_en_instruction':'DP content: English instruction','mt_bn_instruction':'MTBP content: Bengali instruction'}
 rq2=[]
 for model in ['gemma4-12b','qwen3-8b']:
  scores=read(f'bn-translation-router/runs/v2_population/{model}/logprobs.csv')
  def correct(d,keys):
   d=d.set_index('item_key').reindex(keys);assert d.p_A.notna().all()
   return (np.array(list('ABCD'))[d[['p_'+l for l in 'ABCD']].to_numpy(float).argmax(1)]==sample.gold.reindex(keys).to_numpy()).astype(int)
  for folder,vs in variants.items():
   for variant in vs:
    v=read(f'rq2-translation-artifacts/{folder}/results/{model}_{variant}.csv');keys=v.item_key
    rq2.append({'model':model,'variant':variant,**paired(correct(scores[scores.condition.eq('mt')],keys),correct(v,keys),samplegroups.reindex(keys),keys)})
  for variant,base in [('direct_en_instruction','direct'),('mt_bn_instruction','mt')]:
   v=read(f'rq2-translation-artifacts/06_instruction_language/results/{model}_mt_bn_instruction.csv') if variant=='mt_bn_instruction' else scores[scores.condition.eq(variant)]
   keys=sample.index;rq2.append({'model':model,'variant':variant,**paired(correct(scores[scores.condition.eq(base)],keys),correct(v,keys),samplegroups,keys)})
 x=holm(pd.DataFrame(rq2));x.to_csv(OUT/'rq2_statistics.csv',index=False)
 rows=[]
 for variant in names:
  a=x[(x.model=='gemma4-12b')&(x.variant==variant)].iloc[0];b=x[(x.model=='qwen3-8b')&(x.variant==variant)].iloc[0]
  finding='Small sample (n=24)' if a.n<50 else 'Harms both models' if a.hi<0 and b.hi<0 else 'No clear change in either model' if a.lo<=0<=a.hi and b.lo<=0<=b.hi else 'Model-dependent; inspect intervals'
  rows.append({'Manipulation':names[variant],'Paired n':int(a.n),'Gemma change (pp) [95% CI]':ci(a.gain,a.lo,a.hi),'Gemma Holm p':pstr(a.p_holm),'Qwen change (pp) [95% CI]':ci(b.gain,b.lo,b.hi),'Qwen Holm p':pstr(b.p_holm),'Finding':finding})
 save('03_artifact_effects',pd.DataFrame(rows[:7]),'RQ2 — Which controlled translation artifacts harm accuracy?','Effects are perturbed MTBP minus original MTBP on the same items; Holm across 18 artifact/control comparisons.')
 save('04_instruction_controls',pd.DataFrame(rows[7:]),'RQ2 — Instruction-language controls','Content is held fixed; only the instruction language changes.')
 order=read('bn-translation-router/runs/rq2_interventions/accuracy_by_order.csv');o=order.groupby(['model','condition']).accuracy.agg(['mean','min','max']).reset_index();o['model']=o.model.map(M);o['condition']=o.condition.map({'direct':'DP','mt':'MTBP'}).fillna(o.condition)
 o=o.rename(columns={'model':'Model','condition':'Strategy','mean':'Mean accuracy (%)','min':'Lowest rotation (%)','max':'Highest rotation (%)'});o['Validation n']=360
 save('05_order',o.round(2),'RQ2 — Answer-option order sensitivity','Four rotations of the same 360 validation items; ranges are not confidence intervals.')
 lab=read('human-annotation-20261029/analysis-20261101/results/merged_reviews.csv',keep_default_na=False)
 h=[]
 for field,label in [('meaning_preservation','MTBP meaning'),('omission_severity','Omission severity'),('mtbp_language','MTBP language'),('backtranslation_meaning','Round-trip meaning')]:
  for value,n in lab['reviewer1_'+field].value_counts().items():h.append({'Reviewer 1 assessment':label,'Label':value.replace('_',' '),'Prompts':int(n),'Denominator':50})
 save('06_human',pd.DataFrame(h),'RQ2 — Human assessment: Reviewer 1 is the primary reference','50 selected prompts; counts describe this pilot, not population prevalence; Reviewer 2 reconciliation is nonblocking.')
 families=[('Numbers','number_change','Numerical values, ordering and unit/scale preservation','A changed number can be irrelevant to the answer'),('Options','option_meaning_change','Option identity, meaning and per-option quantities','Text overlap cannot certify equivalent meaning'),('Untranslated text','untranslated_text','Script fraction in stem and options','Names and Bengali lexical questions may legitimately retain Bengali'),('References','reference_marker_loss','Missing i/ii/iii/iv references or labels','Marker counts do not resolve relationships'),('Relationships','relationship_change','Source/translation evidence spans','No validated automatic relation detector in this study'),('Omissions','omission','Stem length, structure and dropout score','Length reduction is a proxy; not proof of semantic loss')]
 rows=[]
 for name,tag,measurement,limit in families:
  rows.append({'Feature family':name,'R1 artifact-tag count / 50':int(lab.reviewer1_artifact_types.map(lambda s:tag in s.split(';')).sum()),'What is measured':measurement,'Interpretation limit':limit})
 save('07_feature_meaning',pd.DataFrame(rows),'RQ2 — What the features mean','R1 omission severity is positive on 21 prompts, while the omission artifact tag appears on 1; fields are retained separately.')
 agree=read('human-annotation-20261029/analysis-20261101/results/agreement.csv');agree=agree[agree.field.isin(['meaning_preservation','omission_severity','artifact_types','backtranslation_meaning'])].copy();agree.field=agree.field.str.replace('_',' ')
 save('08_agreement',agree.rename(columns={'field':'Assessment','n':'Double-reviewed n','exact_agreement_pct':'Exact agreement (%)','cohen_kappa':'Cohen κ'}).round(3),'RQ2 — Annotation uncertainty','Agreement is reported transparently; experiments use Reviewer 1 by explicit choice, not an automatically constructed consensus.')
 assoc=read('router-experiments/linguistic-investigation-20261029/02_prompt_complexity/results_v2/validation_associations.csv',dtype={'bin':str})
 binfile=ROOT/'router-experiments/linguistic-investigation-20261029/02_prompt_complexity/results_v2/training_bins.json';bins=json.loads(binfile.read_text())
 feats={'c_stem_words':'Stem word count','c_stem_number_count':'Numbers in stem','c_negation_count':'Negation markers','c_option_overlap_max':'Maximum option token overlap','c_conditional_count':'Conditional markers'}
 rows=[]
 for feature,name in feats.items():
  q=assoc[assoc.benchmark.eq('ALL')&assoc.feature.eq(feature)&assoc.bin.ne('missing')].copy();q['bin']=q.bin.astype(int)
  for bucket in sorted(set([q.bin.min(),q.bin.max()])):
   a=q[q.model.eq('gemma4-12b')&q.bin.eq(bucket)].iloc[0];b=q[q.model.eq('qwen3-8b')&q.bin.eq(bucket)].iloc[0];cuts=bins['gemma4-12b/'+feature]
   label=f'≤ {cuts[0]:.3g}' if bucket==0 and cuts else f'> {cuts[bucket-1]:.3g}' if bucket==len(cuts) else f'({cuts[bucket-1]:.3g}, {cuts[bucket]:.3g}]'
   rows.append({'Source measurement':name,'Training-defined bin':label,'Validation n':int(a.n),'Gemma DP (%)':round(a.baseline,2),'Gemma MTBP (%)':round(a.accuracy,2),'Gemma MTBP−DP [CI]':ci(a.gain_pp,a.ci_low,a.ci_high),'Qwen DP (%)':round(b.baseline,2),'Qwen MTBP (%)':round(b.accuracy,2),'Qwen MTBP−DP [CI]':ci(b.gain_pp,b.ci_low,b.ci_high)})
 save('09_complexity',pd.DataFrame(rows),'RQ2 — Which observable prompt properties accompany difficulty?','Lowest/highest occupied bins; validation associations, not causal effects; length and markers are surface-complexity proxies.')
 syn=read('rq2-translation-artifacts/08_backtranslation/validation_synthetic/results/summary.csv')
 save('10_bt_synthetic',pd.DataFrame({'Known corruption':syn.variant.map(names),'n':syn.n,'chrF detector AUC':syn.AUC_chrF.round(3),'Number-check AUC':syn.AUC_number_missing.round(3),'chrF change ×100 [95% CI]':[ci(g,l,h) for g,l,h in zip(syn.paired_drop_pp,syn.ci_low,syn.ci_high)]}),'RQ2 — Does back-translation detect known synthetic damage?','AUC measures separation, not answering accuracy; 0.5 is chance discrimination.')
 quality=json.loads((ROOT/'router-experiments/linguistic-investigation-20261029/03_translation_fidelity/results/script_quality_summary.json').read_text())
 save('11_bt_quality',pd.DataFrame([['Generation checks passed',quality['generation_valid'],3000],['Low Bengali fraction in BT despite Bengali-majority source',quality['low_Bengali_BT_flag'],3000],['Empty parsed BT stems despite valid generation',quality['empty_parsed_BT_stems'],3000],['Usable for same-language lexical comparison',2070,3000]],columns=['Round-trip diagnostic','Count','Sample n']),'RQ2 — Back-translation measurement quality','Script/empty-stem flags are mechanical diagnostics, not human-validated semantic error labels.')
 detector=read('router-experiments/reviewer1-followup-20261101/results/detector_test.csv');detector['Recall (%)']=100*detector.TP/(detector.TP+detector.FN);detector['Specificity (%)']=100*detector.TN/(detector.TN+detector.FP)
 save('12_detector_human',detector.rename(columns={'target':'R1 target','detector':'Detector','n':'Annotated test n','positive_n':'Positive labels'}).replace({'meaning_change':'Any meaning change','omission':'Omission','a_content_loss_probability':'Content-loss proxy','bt_risk':'Inverse round-trip chrF'}).round(3),'RQ2 — Do the detectors identify Reviewer 1’s real-error labels?','Cutoffs frozen on 20 annotated validation items; only 10 annotated test items; major-change cutoff unavailable (0 validation positives).')
 predictions=read('router-experiments/artifact-informed-20261027/results/predictions.csv');predictions=predictions[predictions.features.eq('model_signals')&predictions.method.isin(R)]
 predictions=predictions.merge(pop[['model','item_key','source_sha256']],on=['model','item_key'],validate='many_to_one')
 rows=[]
 for (method,model),g in predictions.groupby(['method','model']):
  st=paired(g.dp_ok,g.correct,g.source_sha256,g.item_key);rows.append({'method':method,'model':model,**st,'MTBP':100*g.mt_ok.mean(),'MTBP_route':100*g.route_mt.mean(),'oracle_gain':100*(np.maximum(g.dp_ok,g.mt_ok)-g.dp_ok).mean()})
 x=holm(pd.DataFrame(rows));x.to_csv(OUT/'router_statistics.csv',index=False)
 save('13_router',pd.DataFrame({'Router':x.method.map(R),'Model':x.model.map(M),'DP (%)':x.before.round(2),'MTBP (%)':x.MTBP.round(2),'Router (%)':x.after.round(2),'Gain vs DP (pp) [95% CI]':[ci(g,l,h) for g,l,h in zip(x.gain,x.lo,x.hi)],'Holm p (unique sources)':x.p_holm.map(pstr),'Oracle gain vs DP (pp)':x.oracle_gain.round(2),'MTBP route (%)':x.MTBP_route.round(2),'Test n':x.n}),'RQ3 — Can an interpretable router improve DP/MTBP selection?','Same 4,684 test items; oracle is unattainable correctness-aware selection; forest is the reference, not a claim of global optimality.')
 ling=read('router-experiments/linguistic-investigation-20261029/05_interpretation/results/primary_comparisons_with_sensitivity.csv')
 nlp=read('router-experiments/nlp-diagnostics-20261029/results/paired_comparisons.csv');comparisons=[]
 specs=[('Add source complexity','population','model_signals_complexity','vs_model_signals'),('Add translation artifacts','population','model_signals_artifacts','vs_model_signals'),('Add complexity + artifacts','population','combined','vs_model_signals'),('Add back-translation','bt_sample','combined_bt','vs_combined')]
 for title,scope,arm,comp in specs:
  g=ling[ling.scope.eq(scope)&ling.arm.eq(arm)&ling.comparison.eq(comp)]
  for method,q in g.groupby('router'):
   a=q[q.model.eq('gemma4-12b')].iloc[0];b=q[q.model.eq('qwen3-8b')].iloc[0]
   comparisons.append({'Feature change':title,'Router':R[method],'Test n':int(a.n),'Gemma gain (pp) [95% CI]':ci(a.gain_pp,a.ci_low,a.ci_high),'Gemma Holm p':pstr(a.p_holm_unique_source),'Qwen gain (pp) [95% CI]':ci(b.gain_pp,b.ci_low,b.ci_high),'Qwen Holm p':pstr(b.p_holm_unique_source)})
 for title,scope,before,after in [('Add NLP preservation checks','population','existing_features','plus_NLP'),('Filter BT + add NLP checks','bt_sample','raw_BT','checked_BT_plus_NLP')]:
  g=nlp[nlp.scope.eq(scope)&nlp.before.eq(before)&nlp.after.eq(after)]
  for method,q in g.groupby('router'):
   a=q[q.model.eq('gemma4-12b')].iloc[0];b=q[q.model.eq('qwen3-8b')].iloc[0]
   comparisons.append({'Feature change':title,'Router':R[method],'Test n':int(a.n),'Gemma gain (pp) [95% CI]':ci(a.gain_pp,a.ci_low,a.ci_high),'Gemma Holm p':pstr(a.p_holm_unique_source),'Qwen gain (pp) [95% CI]':ci(b.gain_pp,b.ci_low,b.ci_high),'Qwen Holm p':pstr(b.p_holm_unique_source)})
 save('14_feature_ablations',pd.DataFrame(comparisons).sort_values(['Router','Feature change']),'RQ3 — Do linguistic and translation features add routing value?','Each gain uses its matched reference; 750-item arms retrain on the 3,000-item sample; Holm families: 56 linguistic and 20 NLP comparisons.')
 cand=read('router-experiments/tree-controls-final-20261101/results/validation_candidates.csv');res=read('router-experiments/tree-controls-final-20261101/results/results.csv');rows=[]
 for (model,arm),g in cand.groupby(['model','arm']):
  base=res[res.model.eq(model)&res.arm.eq('baseline')].iloc[0];best=100*g.correct.max()/4672
  rows.append({'Model':M[model],'Control':{'leaf_size_only':'Leaf size','cutoff_only':'Switching cutoff','joint':'Leaf size + cutoff'}[arm],'Candidates evaluated':len(g),'Baseline validation (%)':round(base.validation_accuracy,3),'Best candidate validation (%)':round(best,3),'Improvement (pp)':round(best-base.validation_accuracy,3),'Adoption':'Retain original tree: no validation gain'})
 save('15_tree_controls',pd.DataFrame(rows),'RQ3 — Did the remaining tree controls improve validation accuracy?','Leaf sizes 10–160; cutoffs 0.30–0.70; depths 1–4; at most four leaves; test never chooses the adopted router.')
 failed=res[res.arm.eq('joint')]
 save('16_selector_sensitivity',pd.DataFrame({'Model':failed.model.map(M),'Additional Pareto candidate':'Always DP (one leaf)','Selected under nearest-ideal tie':'Always DP','Test accuracy (%)':failed.accuracy.round(2),'Adoption':'Not adopted: no validation improvement over reference'}),'RQ3 — Selection-rule sensitivity','Adding the one-leaf DP policy creates equal-distance Pareto endpoints; fewer-leaf tie-breaking sacrifices accuracy; original routers retained.')
 gates=read('router-experiments/reviewer1-followup-20261101/results/router_gates.csv');rows=[]
 for (method,target,detector),g in gates.groupby(['router','target','detector']):
  a=g[g.model.eq('gemma4-12b')].iloc[0];b=g[g.model.eq('qwen3-8b')].iloc[0]
  rows.append({'Router':R[method],'R1 calibration target':target.replace('_',' '),'Veto detector':{'bt_risk':'Inverse round-trip chrF','a_content_loss_probability':'Content-loss proxy'}[detector],'Test n':int(a.n),'Gemma change (pp) [95% CI]':ci(a.gain_pp,a.ci_low,a.ci_high),'Qwen change (pp) [95% CI]':ci(b.gain_pp,b.ci_low,b.ci_high),'Qwen Holm p':pstr(b.p_holm),'Adoption':'Keep original router'})
 save('17_r1_gates',pd.DataFrame(rows),'RQ3 — Do Reviewer 1–calibrated safety gates help?','Flags override MTBP → DP; frozen full-population routers; 750-item results use a subset, not the separately trained sample routers; no gate adopted.')
 leaf=read('router-experiments/router-interpretation-20261028/layer_analysis/leaf_outcomes.csv')
 paths={('gemma4-12b',2):'Lower DP confidence; models disagree under MTBP',('gemma4-12b',3):'Lower DP confidence; models agree under MTBP',('gemma4-12b',5):'Higher DP confidence; lower MTBP confidence',('gemma4-12b',6):'Both confidence thresholds exceeded',('qwen3-8b',1):'Models disagree under DP',('qwen3-8b',2):'Models agree under DP'}
 save('18_tree_leaves',pd.DataFrame({'Model':leaf.model.map(M),'Branch condition':[paths[(m,int(n))] for m,n in zip(leaf.model,leaf.node)],'Choice':leaf.route,'Validation n':leaf.validation_n,'DP (%)':leaf.validation_DP_accuracy.round(2),'MTBP (%)':leaf.validation_MTBP_accuracy.round(2),'Rescues vs DP':np.where(leaf.route.eq('MTBP'),leaf.MTBP_only_correct,0),'Harms vs DP':np.where(leaf.route.eq('MTBP'),leaf.DP_only_correct,0),'Net correct':leaf.net_answers_vs_DP}),'RQ3 — What each tree branch achieves','Validation evidence; training uses only cases where exactly one route is correct; branch probabilities are not calibrated answer accuracy.')
 save('19_rules',pd.DataFrame([
 ['Gemma decision tree','Choose MTBP if DP confidence ≤ 0.9983469545841217 AND both models agree under MTBP; otherwise DP','125 rescues − 111 harms = 14 net validation answers'],
 ['Qwen decision tree','Choose MTBP if models disagree under DP; otherwise DP','268 rescues − 139 harms = 129 net validation answers'],
 ['Random forest','Mean probability from 300 trees > validation cutoff, AND own DP/MTBP answers differ','Component tree paths do not represent the whole forest'],
 ],columns=['Router','Exact decision policy','Interpretation']),'RQ3 — Interpretable routing rules','Other-model answers supply signals; the output is always the target model’s DP or MTBP answer; confidence is normalized over answer letters.')
 save('20_conclusions',pd.DataFrame([
 ['RQ2: controlled harm','Content deletion hurts both models; larger deletion has a larger observed effect','Do not infer that all other defects are harmless'],
 ['RQ2: feature meaning','Surface measurements identify patterns, not verified semantic causes','Human labels and script checks expose measurement limitations'],
 ['RQ2: difficulty','Confidence/disagreement and text complexity describe different aspects of difficulty','Length is not a validated reasoning-difficulty scale'],
 ['RQ3: useful routing','Simple confidence/agreement rules improve over DP on the reused test','Predictive association; not a causal explanation or global optimum'],
 ['RQ3: additional features','Richer artifacts, NLP checks and round trips did not establish reliable added gains','Negative results are evidence about these measurements, not all possible features'],
 ['RQ3: remaining controls','No leaf-size/cutoff candidate improved validation accuracy within the fixed simplicity budget','Retain the original trees; no test-selected replacement'],
 ['Reviewer 1 follow-up','Detector-based DP vetoes did not improve the routers and can discard MTBP rescues','Primary labels accepted; disagreement and small sample remain limitations'],
 ],columns=['Research conclusion','Evidence-supported statement','Boundary']),'Thesis conclusions — supported claims and limits')
 save('21_limits',pd.DataFrame([
 ['Test reuse','Router test sets were inspected across experiments; findings are exploratory'],
 ['Statistical units','CIs resample source groups; unique-source p-values are sensitivity tests on a slightly different denominator'],
 ['Multiple comparisons','Holm families are defined per experiment; CIs are pointwise, not simultaneous'],
 ['Human reference','Reviewer 1 primary; 50 selected items; only 10 annotated test items; no prevalence estimate'],
 ['Translation availability','MTBP is a pipeline label, not guaranteed English or preserved meaning'],
 ['Feature acquisition cost','Most reference routers require DP/MTBP outputs and helper-model signals; routing share is not inference cost saving'],
 ['Scope closure','Full-population round trips and new architectures are not required; input-repair pilot is excluded from the thesis narrative'],
 ],columns=['Limitation','Consequence']),'Scope and limitations')
 (HERE/'catalog.json').write_text(json.dumps(CAT,ensure_ascii=False,indent=2)+'\n')
 (HERE/'manifest.json').write_text(json.dumps({'job_id':os.environ['SLURM_JOB_ID'],'notebook_snapshot_commit':'6958db3','inputs':INPUTS,'bootstrap_draws':5000,'selection':'No new models selected by test; original tree/forest references retained','script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
 import subprocess
 subprocess.run([sys.executable,str(HERE/'build_notebook.py')],check=True)
 (HERE/'COMPLETE').write_text('All tables collated and notebook executed; original source results preserved.\n')
if __name__=='__main__':main()
