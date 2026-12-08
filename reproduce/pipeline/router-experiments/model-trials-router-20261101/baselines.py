import os,sys,json,hashlib
from pathlib import Path
import pandas as pd
H=Path(__file__).resolve().parent;R=H.parents[1];O=H/'results'
sys.path.insert(0,str(R/'bn-translation-router/src'));sys.path.insert(0,str(R/'thesis-statistics'))
from bnrouter.config import outcome_files
from paired_statistics import paired,holm

def main():
 assert os.environ.get('SLURM_JOB_ID');rows=[];coverage=[];inputs={}
 for model in ['gemma4-12b','qwen3-8b','tiny-aya-fire','claude-haiku-4.5']:
  for bench in ['belebele','bluck','bennumeval','bnmmlu']:
   if model=='claude-haiku-4.5':
    folder=R/'model-trials/online-models/claude'/bench/'runs'
    paths=sorted(folder.glob('*_results.csv')) if bench!='bnmmlu' else sorted(folder.glob('*_results20k.csv'))
   else:
    path=outcome_files(bench)[model];paths=sorted(path.glob('*_results.csv')) if path.is_dir() else [path]
   assert paths
   frames=[]
   for p in paths:
    inputs[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest();frames.append(pd.read_csv(p,keep_default_na=False))
   d=pd.concat(frames,ignore_index=True);assert d.sample_id.is_unique
   def truth(s):return s.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
   before,after=truth(d.direct_correct),truth(d.sarvam_correct)
   valid=before.notna()&after.notna()&d.translated_prompt_en.ne('')
   for col in ['translation_error','direct_error','sarvam_error']:valid &= d[col].str.strip().eq('')
   if 'evaluation_valid' in d:valid &= truth(d.evaluation_valid).fillna(False)
   q=d[valid];source='mcq_prompt_bn' if 'mcq_prompt_bn' in d else 'direct_prompt_bn'
   groups=q[source].astype(str).map(lambda s:hashlib.sha256(' '.join(s.split()).encode()).hexdigest())
   stats=paired(before[valid],after[valid],groups,q.sample_id)
   rows.append({'model':model,'benchmark':bench,**stats,'oracle_gain':100*(~before[valid].astype(bool)&after[valid].astype(bool)).mean()})
   coverage.append({'Model':model,'Benchmark':bench,'Trial rows':len(d),'Valid paired n':len(q),'Excluded invalid/error pairs':int((~valid).sum())})
 x=holm(pd.DataFrame(rows));x.to_csv(O/'all_model_baseline_statistics.csv',index=False)
 pd.DataFrame({'model':x.model,'benchmark':x.benchmark,'n':x.n,'DP':x.before,'MTBP':x.after,'MTBP-DP':x.gain,'Oracle gain':x.oracle_gain}).to_csv(O/'all_model_trial_baselines.csv',index=False)
 pd.DataFrame(coverage).to_csv(O/'all_model_trial_coverage.csv',index=False)
 (O/'baseline_manifest.json').write_text(json.dumps({'job_id':os.environ['SLURM_JOB_ID'],'inputs':inputs,'scope':'Four models, four benchmarks, all eligible answer types; each row uses its own paired valid translations','Claude':'Independent fresh translations; do not treat cross-model cohorts as identical','statistics':'5000 source bootstrap, unique-source exact McNemar sensitivity, Holm16'},indent=2))
 print(x[['model','benchmark','n','before','after','gain','oracle_gain']].to_string(index=False))
if __name__=='__main__':main()
