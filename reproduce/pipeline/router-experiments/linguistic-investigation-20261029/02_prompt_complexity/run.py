import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from features import extract,self_test,LEXICONS
from associations import analyze

def main():
    out=begin('02_prompt_complexity',[PARENT/'population_features.csv',ROOT/'bn-translation-router/runs/v2_population/input.csv'],result_dir='results_v2')
    self_test()
    t=texts();f=pd.DataFrame([{'item_key':r.item_key,**extract(r.direct_prompt)} for r in t.itertuples()])
    assert f.item_key.is_unique and not f.isna().any().any()
    f.to_csv(out/'source_features.csv',index=False)
    d=data().merge(f,on='item_key',validate='many_to_one');cols=[c for c in f if c.startswith('c_')]
    assert len(d)==len(data()) and not d[cols].isna().any().any()
    dump(out/'lexicons.json',LEXICONS)
    t.sample(30,random_state=SEED).merge(f,on='item_key').to_csv(out/'measurement_audit.csv',index=False)
    analyze(d,cols,out)
    (out/'checks.txt').write_text('Hand-constructed extraction checks passed; unique keys; full coverage; source-disjoint splits.\n')
    finish(out)
if __name__=='__main__':main()
