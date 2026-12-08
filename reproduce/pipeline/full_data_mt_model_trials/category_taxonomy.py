import pandas as pd

MERGED_CATEGORIES = [
    'Mathematical & Quantitative Reasoning',
    'Science & Technology',
    'Language & Literature',
    'Social Sciences, Culture & General Knowledge',
    'Reading Comprehension & General Reasoning',
]
BNMMLU_CATEGORY_MAP = {
    'Statistics: Probability & Inference': MERGED_CATEGORIES[0],
    'Elementary Mathematics': MERGED_CATEGORIES[0],
    'Agricultural Sciences': MERGED_CATEGORIES[1],
    'Cell Biology & Genetics': MERGED_CATEGORIES[1],
    'Physical & Analytical Chemistry': MERGED_CATEGORIES[1],
    'Human Biology & Anatomy': MERGED_CATEGORIES[1],
    'Inorganic Chemistry': MERGED_CATEGORIES[1],
    'Organic Chemistry': MERGED_CATEGORIES[1],
    'Conceptual Physics (basic laws)': MERGED_CATEGORIES[1],
    'General Science': MERGED_CATEGORIES[1],
    'Ecology & Environmental Biology': MERGED_CATEGORIES[1],
    'Programming & Algorithms': MERGED_CATEGORIES[1],
    'Networking & Security': MERGED_CATEGORIES[1],
    'AI & Data Science Basics': MERGED_CATEGORIES[1],
    'Thermodynamics & Electromagnetism': MERGED_CATEGORIES[1],
    'Mechanics': MERGED_CATEGORIES[1],
    'Relativity & Modern Physics': MERGED_CATEGORIES[1],
    'Bengali Language & Syntax': MERGED_CATEGORIES[2],
    'Bengali Literature': MERGED_CATEGORIES[2],
    'Bengali Poetry': MERGED_CATEGORIES[2],
    'Critical Thinking': MERGED_CATEGORIES[4],
    'Formal Logic': MERGED_CATEGORIES[4],
    'Entrepreneurship': MERGED_CATEGORIES[3],
    'History & Culture (Bangladesh/World basics)': MERGED_CATEGORIES[3],
    'Banking & Investment': MERGED_CATEGORIES[3],
    'Production & Operations': MERGED_CATEGORIES[3],
    'Business Strategy & Management': MERGED_CATEGORIES[3],
    'Miscellaneous GK (sports, arts, pop culture)': MERGED_CATEGORIES[3],
    'Comparative Religion': MERGED_CATEGORIES[3],
    'Economics': MERGED_CATEGORIES[3],
    'Global Facts & Current Affairs': MERGED_CATEGORIES[3],
    'Moral & Ethical Studies': MERGED_CATEGORIES[3],
    'Civics & Governance': MERGED_CATEGORIES[3],
    'Corporate Finance': MERGED_CATEGORIES[3],
    'Geography': MERGED_CATEGORIES[3],
    'Cognitive Psychology': MERGED_CATEGORIES[3],
    'Behavioral Psychology': MERGED_CATEGORIES[3],
    'Social Work & Welfare': MERGED_CATEGORIES[3],
}
BNMMLU_MISSING_SUBJECT_OVERRIDES = {
    'bnmmlu-full-71250': MERGED_CATEGORIES[1],
    'bnmmlu-full-71665': MERGED_CATEGORIES[1],
    'bnmmlu-full-71666': MERGED_CATEGORIES[1],
    'bnmmlu-full-76749': MERGED_CATEGORIES[3],
    'bnmmlu-full-76935': MERGED_CATEGORIES[3],
    'bnmmlu-full-77133': MERGED_CATEGORIES[3],
    'bnmmlu-full-77237': MERGED_CATEGORIES[3],
}

def merged_categories(frame, benchmark_key):
    if benchmark_key == 'belebele':
        return pd.Series(MERGED_CATEGORIES[4], index=frame.index)
    if benchmark_key == 'bennumeval':
        return pd.Series(MERGED_CATEGORIES[0], index=frame.index)
    if benchmark_key == 'bluck':
        return frame.category.map({
            'Phonetics': MERGED_CATEGORIES[2], 'Semantics': MERGED_CATEGORIES[2],
            'Culture': MERGED_CATEGORIES[3], 'History': MERGED_CATEGORIES[3],
        })
    mapped = frame.subject_name.map(BNMMLU_CATEGORY_MAP)
    missing_subject = frame.subject_name.astype(str).str.strip().eq('')
    mapped.loc[missing_subject] = frame.loc[missing_subject, 'sample_id'].map(BNMMLU_MISSING_SUBJECT_OVERRIDES)
    if mapped.isna().any():
        unknown = sorted(frame.loc[mapped.isna(), 'subject_name'].unique())
        raise ValueError(f'Unmapped BnMMLU subjects: {unknown}')
    return mapped
