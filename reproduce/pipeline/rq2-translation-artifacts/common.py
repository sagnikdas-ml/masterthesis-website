import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
THESIS = ROOT.parent
SAMPLE_CSV = ROOT / 'sample' / 'sample.csv'
POP_INPUT = THESIS / 'bn-translation-router' / 'runs' / 'v2_population' / 'input.csv'
SIGNALS = THESIS / 'bn-translation-router' / 'runs' / 'rq2_rq3_v3' / 'population_signals.csv'
SEED = 20261027
QUOTA = {'bnmmlu': 300, 'bluck': 300, 'belebele': 300, 'bennumeval': 300}
CLEAN_THRESHOLD = 0.05
LABEL_QUOTA = {'bnmmlu': 20, 'belebele': 20, 'bluck': 8, 'bennumeval': 2}
INSTRUCTION_PREFIXES = ('শুধু একটি অপশন', 'Return only one option', 'সঠিক বিকল্পটি', 'Choose the correct option')
OPTION_LINE = re.compile(r'^\s*\(?[A-D][\.\)]', re.MULTILINE)
SYMBOLS = re.compile(r'[\$\\\^\{\}=×÷<>|_]')
NEUTRAL = ['Please read the following question carefully.',
           'Take your time and consider each option before answering.',
           'The question below is taken from a general knowledge set.']


def split_instruction(prompt):
    parts = str(prompt).rsplit('\n\n', 1)
    if len(parts) == 2 and parts[1].strip().startswith(INSTRUCTION_PREFIXES):
        return parts[0], '\n\n' + parts[1]
    return str(prompt), ''


def split_stem(body):
    match = OPTION_LINE.search(body)
    if match is None:
        return body, ''
    return body[:match.start()], body[match.start():]


def rng_for(item_key, tag):
    return np.random.default_rng(zlib.crc32(f'{SEED}:{tag}:{item_key}'.encode()))


def corrupt_number(item_key, prompt):
    body, suffix = split_instruction(prompt)
    stem, options = split_stem(body)
    found = list(re.finditer(r'\d+', stem))
    if not found:
        return None
    m = found[0]
    last = m.group(0)[-1]
    changed = m.group(0)[:-1] + str((int(last) + 1) % 10)
    return stem[:m.start()] + changed + stem[m.end():] + options + suffix


def strip_symbols(item_key, prompt):
    body, suffix = split_instruction(prompt)
    stem, options = split_stem(body)
    if not SYMBOLS.search(stem):
        return None
    return SYMBOLS.sub('', stem) + options + suffix


def pad(ratio):
    def apply(item_key, prompt):
        body, suffix = split_instruction(prompt)
        stem, options = split_stem(body)
        words = len(stem.split())
        if words == 0:
            return None
        filler, total, i = [], 0, 0
        while total < (ratio - 1) * words:
            sentence = NEUTRAL[i % len(NEUTRAL)]
            filler.append(sentence)
            total += len(sentence.split())
            i += 1
        return ' '.join(filler) + ' ' + stem + options + suffix
    return apply


def preamble_meta(item_key, prompt):
    body, suffix = split_instruction(prompt)
    return ('Here is the English translation of the question:\n\n' + body +
            '\n\n(Translated from Bengali.)' + suffix)


def drop_words(fraction):
    def apply(item_key, prompt):
        body, suffix = split_instruction(prompt)
        stem, options = split_stem(body)
        words = stem.split()
        if len(words) < 5:
            return None
        rng = rng_for(item_key, f'drop{fraction}')
        keep = rng.random(len(words)) >= fraction
        return ' '.join(w for w, k in zip(words, keep) if k) + ('\n' + options if options else '') + suffix
    return apply


VARIANTS = {
    '01_numbers': {'corrupt_number': corrupt_number},
    '02_symbols': {'strip_symbols': strip_symbols},
    '03_length': {'pad_1p5x': pad(1.5), 'pad_2x': pad(2.0)},
    '04_preamble': {'preamble_meta': preamble_meta},
    '05_dropout': {'drop_10': drop_words(0.10), 'drop_25': drop_words(0.25)},
}


BENGALI = re.compile(r'[ঀ-৿]')


def bengali_share(text):
    return len(BENGALI.findall(text)) / max(1, len(text))


def clean_pool():
    pop = pd.read_csv(POP_INPUT, dtype=str, keep_default_na=False)
    signals = pd.read_csv(SIGNALS, dtype={'item_key': str})
    train = signals[signals.version.eq('v3') & signals.model.eq('gemma4-12b') & signals.split.eq('train')]
    frame = pop.merge(train[['item_key']], on='item_key')

    def shares(prompt):
        body, _ = split_instruction(prompt)
        stem, options = split_stem(body)
        return bengali_share(stem), bengali_share(options)
    parts = frame.mt_prompt.map(shares)
    frame['stem_bn_share'] = [a for a, _ in parts]
    frame['option_bn_share'] = [b for _, b in parts]
    return frame[(frame.stem_bn_share < CLEAN_THRESHOLD) & (frame.option_bn_share < CLEAN_THRESHOLD)]


def build_sample():
    frame = clean_pool()
    parts = []
    for benchmark, n in QUOTA.items():
        pool = frame[frame.benchmark.eq(benchmark)]
        parts.append(pool.sample(min(n, len(pool)), random_state=SEED).assign(benchmark_pool=len(pool)))
    sample = pd.concat(parts, ignore_index=True)
    labelled = pd.concat([g.sample(min(LABEL_QUOTA[b], len(g)), random_state=SEED)
                          for b, g in sample.groupby('benchmark')])
    sample['label_set'] = sample.item_key.isin(labelled.item_key)
    cols = ['item_key', 'benchmark', 'gold', 'direct_prompt', 'mt_prompt', 'stem_bn_share', 'option_bn_share',
            'label_set']
    sample = sample[cols]
    SAMPLE_CSV.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(SAMPLE_CSV, index=False)
    sample[sample.label_set].to_csv(SAMPLE_CSV.parent / 'labelling_50.csv', index=False)
    return sample


def load_sample():
    return pd.read_csv(SAMPLE_CSV, dtype=str, keep_default_na=False)


def write_variant_inputs():
    sample = load_sample()
    log = []
    for folder, variants in VARIANTS.items():
        out_dir = ROOT / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, fn in variants.items():
            rows = []
            for row in sample.itertuples():
                new = fn(row.item_key, row.mt_prompt)
                log.append(dict(folder=folder, variant=name, item_key=row.item_key,
                                benchmark=row.benchmark, applies=new is not None))
                if new is not None:
                    rows.append(dict(item_key=row.item_key, benchmark=row.benchmark, gold=row.gold,
                                     direct_prompt=row.direct_prompt, mt_prompt=new))
            pd.DataFrame(rows).to_csv(out_dir / f'input_{name}.csv', index=False)
    pd.DataFrame(log).to_csv(ROOT / 'sample' / 'applicability.csv', index=False)
    return pd.DataFrame(log)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    s = build_sample()
    print('sample', len(s), s.benchmark.value_counts().to_dict())
    log = write_variant_inputs()
    print(log.groupby(['folder', 'variant']).applies.agg(['sum', 'size']).to_string())
