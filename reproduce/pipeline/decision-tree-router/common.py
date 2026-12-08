import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
THESIS = ROOT.parent
sys.path.insert(0, str(THESIS / 'bn-translation-router' / 'src'))
from bnrouter.research import CROSS

LABEL_OR_META = {'item_key', 'dp', 'mt', 'delta', 'harm', 'rescue', 'model', 'split', 'benchmark', 'version',
                 'source_sha256'}


import data as D

MODELS = D.MODELS


def load():
    return D.load()


def feature_columns(frame):
    dist = [c for c in frame.columns if c.startswith('dist_')]
    signals = [c for c in frame.columns if c.startswith(('s_', 'x_'))]
    cols = list(dict.fromkeys(CROSS + dist + signals))
    bad = [c for c in cols if c in LABEL_OR_META]
    if bad:
        raise ValueError(f'label leakage in features: {bad}')
    return cols
