import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from associations import analyze
from bnrouter.research_features import body

def main():
    out=begin('03_translation_fidelity',[BT/'backtranslation_features.csv',BT/'sample_manifest.csv',BT/'backtranslation.jsonl',PARENT/'population_features.csv'])
    assert (BT/'COMPLETE').exists()
    f=pd.read_csv(BT/'backtranslation_features.csv');sample=pd.read_csv(BT/'sample_manifest.csv')
    assert len(f)==3000 and f.item_key.is_unique and set(f.item_key)==set(sample.item_key)
    d=data().merge(f,on='item_key',validate='many_to_one')
    assert len(d)==6000
    cols=['bt_chrf','bt_stem_chrf','bt_num_missing','bt_num_extra','bt_option_missing','bt_word_recovery_ratio','bt_unavailable','bt_truncated',
          'a_number_loss_fraction','a_symbol_loss_fraction','a_stem_word_shortfall','a_sentence_ratio','a_line_ratio','a_option_ratio_spread','a_content_loss_probability','x_negation_missing','x_bn_fraction','x_new_option_collapse']
    analyze(d,cols,out)
    bt={r['item_key']:r for r in map(json.loads,(BT/'backtranslation.jsonl').read_text().splitlines())}
    t=texts();inp=pd.read_csv(BT/'input.csv',keep_default_na=False).merge(t,on='item_key',validate='one_to_one')
    assert all(inp.source_bn.map(body)==inp.direct_prompt.map(body))
    assert all(inp.en_text.map(body)==inp.mt_prompt.map(body))
    d=d.merge(t,on='item_key',validate='many_to_one');d['outcome']=outcome(d)
    rows=[]
    for (model,benchmark,kind),g in d[d.split.eq('val')].groupby(['model','benchmark','outcome']):
        for r in g.sample(min(2,len(g)),random_state=SEED).itertuples():
            rows.append({'model':model,'benchmark':benchmark,'outcome':kind,'item_key':r.item_key,'source':r.direct_prompt,'translation':r.mt_prompt,'backtranslation':bt[r.item_key].get('bt_text',''),'bt_unavailable':r.bt_unavailable,'bt_stem_chrf':r.bt_stem_chrf,'review_status':'pending_assistant_inspection'})
    dump(out/'validation_cases.json',rows)
    audit=ROOT/'router-experiments/natural-content-loss-20261028/data';key=pd.read_csv(audit/'evaluation_key.csv')
    packets=out/'annotation_packets';packets.mkdir(exist_ok=True)
    extra=['negation_change','relationship_reversal','substitution','harmless_paraphrase','referential_load','reasoning_operations','evidence_spans','uncertainty']
    for filename in ['reviewer_A.csv','reviewer_B.csv','adjudicated.csv']:
        q=pd.read_csv(audit/filename,keep_default_na=False)
        for c in extra:
            if c not in q:q[c]=''
        q.to_csv(packets/filename,index=False)
    key.to_csv(packets/'evaluation_key.csv',index=False)
    dump(out/'coverage.json',{'sample_n':3000,'valid':int(f.bt_unavailable.eq(0).sum()),'unavailable':int(f.bt_unavailable.sum()),'human_validation':'pending; packets contain no newly inferred human labels','case_selection':'two per available model/benchmark/outcome group on validation, seed 20261029'})
    finish(out)
if __name__=='__main__':main()
