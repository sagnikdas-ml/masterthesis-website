import re
from collections import Counter
import numpy as np
from bnrouter.research_features import pair_features, question_options, META, MATH
from bnrouter.text import numbers, normalize


def artifact_features(source, translation):
    base = {k:v for k,v in pair_features(source,translation).items() if k.startswith('x_')}
    stem_s, opts_s = question_options(source)
    stem_t, opts_t = question_options(translation)
    stem = pair_features(stem_s,stem_t)
    base.update({'a_stem_'+k[2:]:v for k,v in stem.items() if k.startswith('x_')})
    sn,tn=numbers(stem_s),numbers(stem_t)
    sm,tm=Counter(MATH.findall(stem_s)),Counter(MATH.findall(stem_t))
    sw,tw=normalize(stem_s).split(),normalize(stem_t).split()
    base.update({
        'a_number_loss_fraction':sum((sn-tn).values())/max(sum(sn.values()),1),
        'a_number_add_fraction':sum((tn-sn).values())/max(sum(sn.values()),1),
        'a_symbol_loss_fraction':sum((sm-tm).values())/max(sum(sm.values()),1),
        'a_symbol_add_fraction':sum((tm-sm).values())/max(sum(sm.values()),1),
        'a_stem_word_shortfall':max(0,1-len(tw)/max(len(sw),1)),
        'a_stem_char_shortfall':max(0,1-len(stem_t)/max(len(stem_s),1)),
        'a_sentence_ratio':np.log((1+len(re.findall(r'[।.!?]',stem_t)))/(1+len(re.findall(r'[।.!?]',stem_s)))),
        'a_line_ratio':np.log((1+len(stem_t.splitlines()))/(1+len(stem_s.splitlines()))),
        'a_meta_count':len(META.findall(translation)),
        'a_meta_at_start':bool(META.search(translation[:160])),
    })
    ratios=[np.log((len(opts_t.get(k,''))+1)/(len(v)+1)) for k,v in opts_s.items()]
    base['a_option_min_log_ratio']=min(ratios,default=0)
    base['a_option_max_log_ratio']=max(ratios,default=0)
    base['a_option_ratio_spread']=max(ratios,default=0)-min(ratios,default=0)
    base['a_stem_vs_option_ratio']=base['a_stem_log_char_ratio']-np.mean(ratios or [0])
    return base
