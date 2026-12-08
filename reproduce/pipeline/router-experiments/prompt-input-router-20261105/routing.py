import importlib.util
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'bn-translation-router/src'))
from bnrouter.research_features import pair_features

def load(name, path):
    spec=importlib.util.spec_from_file_location(name, path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module

complexity=load('prompt_complexity',ROOT/'router-experiments/linguistic-investigation-20261029/features.py')
rich=load('prompt_artifacts',ROOT/'router-experiments/artifact-informed-20261027/features.py')
review=load('prompt_review',ROOT/'router-experiments/human-feature-router-20261105/features.py')

def extract_bn(bn):
    return {**{k:v for k,v in pair_features(bn,bn).items() if k.startswith('s_')}, **complexity.extract(bn)}

def extract_pair(bn,en):
    return {**extract_bn(bn), **rich.artifact_features(bn,en), **review.review_features(bn,en)}

def route(pack,frame):
    x=frame[pack['features']]
    if pack['method']=='pareto_tree': return pack['estimator'].predict(x)==1
    if pack['cut'] is None: return np.zeros(len(x),dtype=bool)
    est=pack['estimator']
    return est.predict_proba(x)[:,list(est.classes_).index(1)] > pack['cut']

def choose(pack,bn,en=None):
    if pack['regime']=='bn_only':
        values=extract_bn(bn)
    else:
        if en is None: raise ValueError('BN + EN router requires the translated prompt.')
        values=extract_pair(bn,en)
    frame=pd.DataFrame([values])[pack['features']]
    return ('MTBP' if route(pack,frame)[0] else 'DP'),frame
