import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RQ2 = HERE.parents[1]
sys.path.insert(0, str(RQ2))
import common as C

VARIANTS = [('01_numbers', 'corrupt_number'), ('05_dropout', 'drop_10'), ('05_dropout', 'drop_25')]

if __name__ == '__main__':
    sample = C.load_sample().set_index('item_key')
    rows = []
    for folder, variant in VARIANTS:
        frame = pd.read_csv(RQ2 / folder / f'input_{variant}.csv', dtype=str, keep_default_na=False)
        for r in frame.itertuples():
            en, _ = C.split_instruction(r.mt_prompt)
            bn, _ = C.split_instruction(sample.loc[r.item_key, 'direct_prompt'])
            rows.append(dict(item_key=f'{r.item_key}@{variant}', benchmark=r.benchmark, variant=variant,
                             source_bn=bn, en_text=en))
    out = HERE / 'input.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print('wrote', out, len(rows), pd.Series([r['variant'] for r in rows]).value_counts().to_dict())
