import re,unicodedata
from itertools import combinations
import numpy as np
from bnrouter.research_features import question_options
from bnrouter.text import numbers
LEXICONS={
 'negation':['না','নয়','নয়','নেই','নাই','নন','নহে'],
 'exception':['ব্যতীত','ছাড়া','ছাড়া','বাদে','ব্যতিক্রম'],
 'conditional':['যদি','তবে','শর্তে','শর্তসাপেক্ষে','যেক্ষেত্রে'],
 'comparison':['তুলনায়','তুলনায়','চেয়ে','চেয়ে','অধিক','কম','বেশি','সমান','সর্বাধিক','সর্বনিম্ন','বৃহত্তম','ক্ষুদ্রতম'],
 'units':['মিটার','সেন্টিমিটার','কিলোমিটার','মিলিমিটার','কেজি','কিলোগ্রাম','গ্রাম','লিটার','মিলিলিটার','সেকেন্ড','মিনিট','ঘণ্টা','ঘন্টা','টাকা','শতাংশ','কেলভিন','সেলসিয়াস','সেলসিয়াস','নিউটন','জুল','ওয়াট','ওয়াট','ভোল্ট','মোল','কিমি','সেমি','মিমি','kg','km','cm','mm','ml','°c','%']}

def tokens(s):
    return ''.join(c if unicodedata.category(c)[0] in 'LNM' else ' ' for c in s.casefold()).split()

def count_markers(s,terms):
    s=unicodedata.normalize('NFC',s).casefold()
    return sum(len(re.findall(r'(?<![ঀ-৿A-Za-z])'+re.escape(unicodedata.normalize('NFC',t))+r'(?![ঀ-৿A-Za-z])',s)) for t in sorted({unicodedata.normalize('NFC',term) for term in terms}))

def extract(source):
    source=re.sub(r'(?m)^\s*সঠিক বিকল্পটি বেছে নিন। কেবল A অথবা B লিখুন।\s*$', '', source)
    stem,opts=question_options(unicodedata.normalize('NFC',source))
    words=tokens(stem);ow=[tokens(s) for s in opts.values()]
    overlap=[len(set(a)&set(b))/max(1,len(set(a)|set(b))) for a,b in combinations(ow,2)]
    lengths=[len(w) for w in ow]
    out={'c_stem_chars':len(stem),'c_stem_words':len(words),
         'c_sentence_count':sum(bool(x.strip()) for x in re.split(r'[।!?]+|(?<!\d)\.(?!\d)',stem)),
         'c_option_count':len(opts),'c_option_mean_words':float(np.mean(lengths)) if lengths else 0.,
         'c_option_max_words':max(lengths,default=0),'c_option_word_spread':max(lengths,default=0)-min(lengths,default=0),
         'c_option_overlap_max':max(overlap,default=0.),'c_option_overlap_mean':float(np.mean(overlap)) if overlap else 0.,
         'c_stem_number_count':sum(numbers(stem).values()),
         'c_option_number_count':sum(sum(numbers(s).values()) for s in opts.values())}
    out.update({'c_'+name+'_count':count_markers(stem,terms) for name,terms in LEXICONS.items()})
    return out

def self_test():
    s='যদি ১২ মিটার বেশি না হয়, তবে কোনটি?\nA. লাল ফুল\nB. নীল ফুল\nC. ১২\nD. ১৩'
    a=extract(s);b=extract(s+'\n\nশুধু একটি অপশন লেবেল দিন: A, B, C, অথবা D।')
    assert a==b and a['c_option_count']==4 and a['c_stem_number_count']==1
    assert a['c_conditional_count']==2 and a['c_negation_count']==1 and a['c_units_count']==1
    assert count_markers('নারী নয় না',LEXICONS['negation'])==2
    assert extract('১২.৫ মিটার। প্রশ্ন?')['c_sentence_count']==2
    assert extract('plain text')['c_option_count']==0
    assert a['c_option_overlap_max']>0 and extract('')['c_stem_words']==0

    assert extract('প্রশ্ন?\nA. এক\nB. দুই')==extract('প্রশ্ন?\nA. এক\nB. দুই\n\nসঠিক বিকল্পটি বেছে নিন। কেবল A অথবা B লিখুন।')
