import sys,json,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'router-experiments/linguistic-investigation-20261029'))
from common import data,texts,dump,sha,BT,SEED
sys.path.insert(0,str(HERE))
from features import pair,roundtrip,checks,clean,neg,nums
import pandas as pd
import numpy as np

def main():
    assert os.environ.get('SLURM_JOB_ID');checks()
    out=HERE/'features';out.mkdir(exist_ok=True)
    if (out/'COMPLETE').exists():raise SystemExit('Already complete.')
    d=data();t=texts();t=t[t.item_key.isin(d.item_key)]
    f=pd.DataFrame([{'item_key':r.item_key,**pair(r.direct_prompt,r.mt_prompt)} for r in t.itertuples()]);f.to_csv(out/'nlp_features.csv',index=False)
    bt={r['item_key']:r for r in map(json.loads,(BT/'backtranslation.jsonl').read_text().splitlines())};rows=[]
    for r in t[t.item_key.isin(bt)].itertuples():
        q=bt[r.item_key];valid=not q.get('error') and not q.get('truncated') and bool(q.get('bt_text','').strip())
        rows.append({'item_key':r.item_key,**roundtrip(r.direct_prompt,q.get('bt_text',''),valid)})
    b=pd.DataFrame(rows);assert len(b)==3000;b.to_csv(out/'roundtrip_nlp.csv',index=False)
    trainkeys=set(d[d.split.eq('train')].item_key);sample=t[t.item_key.isin(trainkeys)].sort_values('item_key').sample(750,random_state=SEED)
    records=[]
    import re
    for r in sample.itertuples():
        s=clean(r.direct_prompt)
        variants={'identity':s,'whitespace':'\n'+s.replace(' ','  ')+'\n'}
        if nums(s):variants['one_number_changed']=re.sub(r'[0-9০-৯]+','999999',s,count=1)
        if neg(s):variants['negation_removed']=re.sub(r'(?<![ঀ-৿A-Za-z])(?:না|নয়|নয়|নেই|নাই|ব্যতীত|ছাড়া|ছাড়া|not|no|never|except|without|neither)(?![ঀ-৿A-Za-z])','',s,count=1,flags=re.I)
        variants['one_option_removed']=re.sub(r'(?ms)^B[.)].*?(?=^[C-D][.)]|\Z)','',s)
        for variant,v in variants.items():
            records.append({'item_key':r.item_key,'variant':variant,**pair(s,v),**roundtrip(s,v)})
    q=pd.DataFrame(records);q.to_csv(out/'synthetic_checks.csv',index=False)
    agg=[]
    for variant,g in q.groupby('variant'):
        agg.append({'perturbation':variant,'n':len(g),'number_flag_rate':g.n_stem_number_sequence_change.mean(),'option_number_flag_rate':g.n_option_number_change_fraction.gt(0).mean(),'negation_flag_rate':g.n_negation_count_change.gt(0).mean(),'missing_option_flag_rate':g.n_option_label_loss.gt(0).mean(),'mean_BT_token_recall':g.nb_token_recall.mean()})
    pd.DataFrame(agg).to_csv(out/'synthetic_summary.csv',index=False)
    dump(out/'manifest.json',{'job_id':os.environ['SLURM_JOB_ID'],'features_code':sha(HERE/'features.py'),'prepare_code':sha(Path(__file__)),'population':len(f),'roundtrips':len(b),'usable_roundtrips':int(b.nb_usable.sum()),'scope':'Lexical/script proxies, synthetic checks; no human labels or LLM judge; no natural-error accuracy claimed.'})
    (out/'COMPLETE').write_text('Checks and extraction complete.\n')
if __name__=='__main__':main()
