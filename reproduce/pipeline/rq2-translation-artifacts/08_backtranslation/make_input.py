import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C

if __name__ == '__main__':
    sample = C.load_sample()
    rows = []
    for r in sample.itertuples():
        en, _ = C.split_instruction(r.mt_prompt)
        bn, _ = C.split_instruction(r.direct_prompt)
        rows.append(dict(item_key=r.item_key, benchmark=r.benchmark, gold=r.gold, source_bn=bn, en_text=en))
    out = HERE / 'input.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print('wrote', out, len(rows))
