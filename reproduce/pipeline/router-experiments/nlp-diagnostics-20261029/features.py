import re,unicodedata
from difflib import SequenceMatcher
import numpy as np
from bnrouter.research_features import question_options,body

def clean(s):
    s=unicodedata.normalize('NFC',str(s))
    return re.sub(r'(?m)^\s*(?:সঠিক বিকল্পটি বেছে নিন। কেবল A অথবা B লিখুন।|Choose the correct option. Return only A or B.)\s*$','',body(s)).strip()
def digits(s):return ''.join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in s)
def nums(s):return re.findall(r'\d+(?:\.\d+)?',digits(s))
def words(s):return ''.join(c.lower() if unicodedata.category(c)[0] in 'LNM' else ' ' for c in s).split()
def bn_fraction(s):
    letters=[c for c in s if unicodedata.category(c).startswith('L')]
    return sum('\u0980'<=c<='\u09ff' for c in letters)/max(1,len(letters))
def neg(s):
    return len(re.findall(r'(?<![ঀ-৿A-Za-z])(?:না|নয়|নয়|নেই|নাই|ব্যতীত|ছাড়া|ছাড়া|not|no|never|except|without|neither)(?![ঀ-৿A-Za-z])',s.lower()))
def refs(s):return set(re.findall(r'(?<![A-Za-z])(?:iv|iii|ii|i)[.)]',s.lower()))
def pair(source,target):
    s,so=question_options(clean(source));t,to=question_options(clean(target));sn,tn=nums(s),nums(t)
    common=set(so)&set(to)
    return {'n_stem_number_sequence_change':int(sn!=tn),'n_numeric_reordering':int(sn!=tn and sorted(sn)==sorted(tn)),
      'n_negation_count_change':abs(neg(s)-neg(t)),
      'n_reference_marker_loss':len(refs(s)-refs(t)),
      'n_option_number_change_fraction':sum(nums(so[k])!=nums(to[k]) for k in common)/max(1,len(common)),
      'n_option_label_loss':len(set(so)-set(to)),
      'n_MT_stem_bengali_fraction':bn_fraction(t),
      'n_MT_empty_stem':int(not t.strip())}
def roundtrip(source,bt,valid=True):
    s,so=question_options(clean(source));t,to=question_options(clean(bt));sf,tf=bn_fraction(s),bn_fraction(t)
    usable=bool(valid and t.strip() and not(sf>=.5 and tf<.5))
    a,b=set(words(s)),set(words(t));common=set(so)&set(to)
    return {'nb_script_mismatch':int(sf>=.5 and tf<.5),'nb_empty_stem':int(not t.strip()),'nb_usable':int(usable),
       'nb_token_recall':len(a&b)/max(1,len(a)) if usable else np.nan,
       'nb_token_precision':len(a&b)/max(1,len(b)) if usable else np.nan,
       'nb_option_similarity_min':min((SequenceMatcher(None,clean(so[k]),clean(to[k]),autojunk=False).ratio() for k in common),default=0) if usable else np.nan,
       'nb_negation_change':abs(neg(s)-neg(t)) if usable else np.nan,
       'nb_number_sequence_change':int(nums(s)!=nums(t)) if usable else np.nan}
def checks():
    src='যদি ১২ ও ২৩ হয় না?\nA. এক\nB. দুই'
    assert pair(src,src)['n_stem_number_sequence_change']==0
    assert pair(src,src.replace('১২','12').replace('২৩','23'))['n_stem_number_sequence_change']==0
    assert pair(src,src.replace('১২','৯৯'))['n_stem_number_sequence_change']==1
    assert pair(src,src.replace(' না',''))['n_negation_count_change']==1
    assert roundtrip(src,src)['nb_token_recall']==1
    assert roundtrip(src,'Which answer is correct?\nA. one\nB. two')['nb_usable']==0
    assert pair('উদ্দেশ্যi. প্রথম ii. দ্বিতীয়\nA. i ও ii','উদ্দেশ্য প্রথম দ্বিতীয়\nA. i ও ii')['n_reference_marker_loss']==2
