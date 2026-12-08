import re
from bnrouter.research_features import question_options, LANGUAGE_TASK, BN_NEG, EN_NEG
from bnrouter.text import normalise, numbers

BLANK = re.compile(r'_{2,}|\.{3,}|…|[□▢]')
LANG = re.compile(LANGUAGE_TASK.pattern + r'|শব্দ.*অর্থ|এক কথায়|এক কথায়')

def bn_fraction(text):
    letters = [c for c in text if c.isalpha()]
    return sum('\u0980' <= c <= '\u09ff' for c in letters) / max(1, len(letters))

def review_features(source, translation):
    s, so = question_options(source)
    t, to = question_options(translation)
    pairs = [(v, to.get(k, '')) for k, v in so.items()]
    n = max(1, len(pairs))
    retained = sum(normalise(a) == normalise(b) for a, b in pairs) / n
    ob = sum(bn_fraction(b) for _, b in pairs) / n
    lang = bool(LANG.search(s))
    blanks_s, blanks_t = len(BLANK.findall(s)), len(BLANK.findall(t))
    missing_blank = max(0, blanks_s - blanks_t)
    option_in_stem = sum(bool(normalise(v)) and normalise(v).casefold() in normalise(t).casefold()
                         and normalise(v).casefold() not in normalise(s).casefold() for v in to.values())
    return {
        'h_source_language_task': float(lang),
        'h_stem_bn_fraction': bn_fraction(t),
        'h_options_bn_fraction': ob,
        'h_options_retained_fraction': retained,
        'h_stem_retained': float(normalise(s) == normalise(t)),
        'h_stem_option_language_gap': abs(bn_fraction(t) - ob),
        'h_language_task_options_changed': lang * (1-retained),
        'h_language_task_options_bn': lang * ob,
        'h_source_blank_count': blanks_s,
        'h_missing_blank_count': missing_blank,
        'h_blank_lost_option_added_to_stem': float(missing_blank > 0) * option_in_stem,
        'h_option_number_changes': sum(numbers(a) != numbers(b) for a,b in pairs) / n,
        'h_option_numbers_missing': sum(sum((numbers(a)-numbers(b)).values()) for a,b in pairs),
        'h_option_numbers_added': sum(sum((numbers(b)-numbers(a)).values()) for a,b in pairs),
        'h_stem_numbers_missing': sum((numbers(s)-numbers(t)).values()),
        'h_stem_numbers_added': sum((numbers(t)-numbers(s)).values()),
        'h_option_negation_presence_changes': sum(bool(BN_NEG.search(a) or EN_NEG.search(a)) != bool(BN_NEG.search(b) or EN_NEG.search(b)) for a,b in pairs) / n,
        'h_option_parse_incomplete': float(len(so) != 4 or len(to) != 4),
    }
