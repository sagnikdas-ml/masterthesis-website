import os, sys, re, json, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(ROOT/'bn-translation-router/src'))
from common import clean_pool, split_instruction, split_stem
from bnrouter.letter_logprobs import run, MODELS
from bnrouter.sample_answers import MT_SYSTEM
from transformers import AutoTokenizer, AutoProcessor
assert os.environ.get('SLURM_JOB_ID'), 'Run on Slurm GPU only'
model=os.environ['MODEL']; out=HERE/model; out.mkdir(exist_ok=True)
assert not (out/'COMPLETE').exists()
reviews=pd.read_csv(ROOT/'human-annotation-20261029/Review_Sheet_Oct2026 - reviewer1.csv').fillna('')
evidence=[]
for r in reviews.to_dict('records'):
 for artifact in r['reviewer1_artifact_types'].split(';'):
  if artifact not in ('none','unclear',''):
   evidence.append(dict(annotation_id=r['annotation_id'],artifact=artifact.strip(),evidence=r['reviewer1_evidence_spans'],notes=r['reviewer1_notes']))
pd.DataFrame(evidence).to_csv(out/'human_signals.csv',index=False)
inputs = [Path(__file__), HERE/'PROTOCOL.txt', HERE.parent/'common.py',
          ROOT/'human-annotation-20261029/Review_Sheet_Oct2026 - reviewer1.csv',
          ROOT/'bn-translation-router/runs/v2_population/input.csv',
          ROOT/'bn-translation-router/runs/rq2_rq3_v3/population_signals.csv',
          ROOT/'bn-translation-router/src/bnrouter/letter_logprobs.py']
(out/'input_hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}, indent=2))
pool=clean_pool().drop_duplicates('item_key'); rows=[]; manifest=[]
for r in pool.itertuples():
 body,suffix=split_instruction(r.mt_prompt); stem,options=split_stem(body)
 src,_=split_instruction(r.direct_prompt); srcstem,srcoptions=split_stem(src)
 variants={}
 if options and srcoptions and re.findall(r'^\s*([A-D])[.)]',options,re.M)==re.findall(r'^\s*([A-D])[.)]',srcoptions,re.M):
  variants['source_options']=stem+srcoptions+suffix
 if srcstem and options: variants['source_stem']=srcstem+options+suffix
 matches=[m for m in re.finditer(r'(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?![\w.])',stem) if not re.search(r'Question\s*$',stem[:m.start()],re.I)]
 if matches:
  m=matches[0]; value=float(m.group().replace(',','')); changed=format(value+1,'g')
  variants['number_plus_one']=stem[:m.start()]+changed+stem[m.end():]+options+suffix
  variants['number_times_ten']=stem[:m.start()]+format(value*10 if value else 10,'g')+stem[m.end():]+options+suffix
 if re.search(r'_{2,}',stem):
  for label,txt in re.findall(r'^\s*([A-D])[.)]\s*(.+)$',options,re.M):
   variants['blank_filled_'+label]=re.sub(r'_{2,}',lambda _:txt.strip(),stem,count=1)+options+suffix
 variants={k:v for k,v in variants.items() if v!=r.mt_prompt}
 if not variants: continue
 for variant,prompt in {'baseline':r.mt_prompt,**variants}.items():
  key=r.item_key+'::'+variant
  rows.append(dict(item_key=key,benchmark=r.benchmark,gold=r.gold,direct_prompt=r.direct_prompt,mt_prompt=prompt))
  manifest.append(dict(item_key=key,original_key=r.item_key,benchmark=r.benchmark,gold=r.gold,variant=variant))
frame=pd.DataFrame(rows); meta=pd.DataFrame(manifest)
assert not frame.empty and frame.item_key.is_unique
assert frame.gold.isin(list('ABCD')).all()
meta.groupby(['variant','benchmark']).size().rename('applicable_before_token_filter').to_csv(out/'applicability.csv')
frame.to_csv(out/'input.csv',index=False);meta.to_csv(out/'manifest.csv',index=False)
processor=AutoProcessor.from_pretrained(MODELS[model]) if model.startswith('gemma') else None
tok=processor.tokenizer if processor else AutoTokenizer.from_pretrained(MODELS[model])
lengths=[]
for r in frame.itertuples():
 text=tok.apply_chat_template([{'role':'system','content':MT_SYSTEM},{'role':'user','content':r.mt_prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
 lengths.append(len(tok(text,truncation=False)['input_ids']))
meta['tokens']=lengths
meta.to_csv(out/'token_lengths.csv',index=False)
bad=set(meta.loc[meta.tokens>4096,'original_key'])
meta[meta.original_key.isin(bad)].to_csv(out/'excluded_items.csv',index=False)
frame=frame[~meta.original_key.isin(bad)].copy();meta=meta[~meta.original_key.isin(bad)].copy()
assert not frame.empty, 'No items remain after truncation checks'
frame.to_csv(out/'scoring_input.csv',index=False)
(out/'protocol.json').write_text(json.dumps({'reviewer':'reviewer1','pool':'all script-eligible train items; not human-validated clean','eligible_items':len(pool),'excluded_truncation_items':len(bad),'input_sha256':hashlib.sha256((out/'scoring_input.csv').read_bytes()).hexdigest(),'scope':'synthetic sensitivity, not natural prevalence or router improvement','gold':'original benchmark gold; measures retention of source-task correctness'},indent=2))
run(out/'scoring_input.csv',out/'scores.csv',model_key=model,batch_size=4,conditions=('mt',))
scores=pd.read_csv(out/'scores.csv');assert scores.item_key.is_unique and len(scores)==len(meta)
assert set(scores.item_key)==set(meta.item_key)
assert scores.condition.eq('mt').all() and scores.model.eq(model).all()
assert scores.pred.isin(list('ABCD')).all()
data=meta.merge(scores,on='item_key',validate='one_to_one');data['correct']=data.pred==data.gold
data.to_csv(out/'item_results.csv',index=False)
base=data[data.variant=='baseline'][['original_key','correct']].rename(columns={'correct':'baseline_correct'})
paired=data[data.variant!='baseline'].merge(base,on='original_key',validate='many_to_one')
paired.to_csv(out/'paired_results.csv',index=False)
results=[];rng=np.random.default_rng(20261103)
for (variant,benchmark),g in pd.concat([paired,paired.assign(benchmark='ALL')]).groupby(['variant','benchmark']):
 delta=g.correct.astype(int).to_numpy()-g.baseline_correct.astype(int).to_numpy()
 boot=np.array([rng.choice(delta,len(delta),replace=True).mean()*100 for _ in range(2000)])
 harmed=int((g.baseline_correct & ~g.correct).sum()); rescued=int((~g.baseline_correct & g.correct).sum())
 results.append(dict(model=model,variant=variant,benchmark=benchmark,n=len(g),baseline_correct=int(g.baseline_correct.sum()),harmed=harmed,rescued=rescued,baseline_accuracy=100*g.baseline_correct.mean(),perturbed_accuracy=100*g.correct.mean(),delta_pp=100*delta.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),failure_among_baseline_correct_pct=100*harmed/g.baseline_correct.sum() if g.baseline_correct.sum() else np.nan))
effects=pd.DataFrame(results)
effects.to_csv(out/'effects.csv',index=False)
report = ['Review-driven RQ2: paired synthetic artifact effects',
          'Reviewer 1 defines hypotheses; router work is outside scope.',
          'Delta is perturbed minus baseline accuracy in percentage points.',
          'Original benchmark gold measures source-task correctness.',
          'Intervals are exploratory and unadjusted; natural prevalence is not measured.',
          'The baseline pool passes a script filter, not human fidelity validation.',
          'Language restoration is a language sensitivity control, not proof of semantic corruption.',
          'Coverage: untranslated text, numeric changes, blank filling. Other review labels remain untested.',
          '', effects.round(3).to_string(index=False)]
(out/'report.txt').write_text('\n'.join(report)+'\n')
(out/'COMPLETE').write_text('Paired scoring and analysis complete.\n')
