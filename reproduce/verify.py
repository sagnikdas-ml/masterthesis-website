import json
import sys
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"

THESIS = [
    ("Table 4.3", "rq3_split", {"split": "Total"}, {"Train": 14064, "Validation": 4672, "Test": 4684}, 0),
    ("Table 5.2", "banglamath_agreement", {"model": "gemma4-12b"}, {"assessable_overlap": 46, "cohen_kappa": .751}, .0005),
    ("Table 5.2", "banglamath_agreement", {"model": "qwen3-8b"}, {"assessable_overlap": 40, "cohen_kappa": .591}, .0005),
    ("Table 5.2", "banglamath_agreement", {"model": "tiny-aya-fire"}, {"assessable_overlap": 22, "cohen_kappa": .748}, .0005),
    ("Table 5.2", "banglamath_accuracy", {"model": "gemma4-12b"}, {"dp": 74, "mtbp": 79, "oracle": 93, "oracle_gain": 19}, .5),
    ("Table 5.2", "banglamath_accuracy", {"model": "qwen3-8b"}, {"dp": 50, "mtbp": 62, "oracle": 84, "oracle_gain": 34}, .5),
    ("Table 5.2", "banglamath_accuracy", {"model": "tiny-aya-fire"}, {"dp": 21, "mtbp": 35, "oracle": 51, "oracle_gain": 30}, .5),
    ("Section 5.2", "rq1_categories", {"family": "General science"}, {"delta": 5.28}, .006),
    ("Section 5.2", "rq1_categories", {"family": "Vocabulary & lexical meaning"}, {"delta": -14.25}, .006),
    ("Section 5.2", "rq1_categories", {"family": "Spelling, letters & sound"}, {"delta": -10.09}, .006),
    ("Table 5.3", "rq2_human", {"item": "Meaning preservation", "judgment": "preserved"}, {"Reviewer 1": 32, "Reviewer 2": 39}, 0),
    ("Table 5.3", "rq2_human", {"item": "Meaning preservation", "judgment": "minor change"}, {"Reviewer 1": 16, "Reviewer 2": 6}, 0),
    ("Table 5.3", "rq2_human", {"item": "Meaning preservation", "judgment": "major change"}, {"Reviewer 1": 2, "Reviewer 2": 5}, 0),
    ("Table 5.3", "rq2_human", {"item": "Omission", "judgment": "none"}, {"Reviewer 1": 29, "Reviewer 2": 47}, 0),
    ("Table 5.3", "rq2_human", {"item": "Omission", "judgment": "minor"}, {"Reviewer 1": 19, "Reviewer 2": 3}, 0),
    ("Table 5.3", "rq2_human", {"item": "Omission", "judgment": "major"}, {"Reviewer 1": 2, "Reviewer 2": 0}, 0),
    ("Table 5.3", "rq2_human", {"item": "Language of translated prompt", "judgment": "English"}, {"Reviewer 1": 39, "Reviewer 2": 29}, 0),
    ("Table 5.3", "rq2_human", {"item": "Language of translated prompt", "judgment": "mixed"}, {"Reviewer 1": 1, "Reviewer 2": 11}, 0),
    ("Table 5.3", "rq2_human", {"item": "Language of translated prompt", "judgment": "Bengali"}, {"Reviewer 1": 10, "Reviewer 2": 10}, 0),
    ("Table 5.3", "rq2_human", {"item": "Harmless paraphrasing", "judgment": "Yes"}, {"Reviewer 1": 49, "Reviewer 2": 42}, 0),
    ("Section 5.3.1", "rq2_artifact_types", {"artifact": "Untranslated text"}, {"prompts": 24}, 0),
    ("Figure 5.4", "rq2_automatic_patterns", {"pattern": "Numbers changed", "model": "gemma4-12b", "present": True}, {"fail_rate": 25}, .5),
    ("Figure 5.4", "rq2_automatic_patterns", {"pattern": "Math symbols changed", "model": "gemma4-12b", "present": True}, {"fail_rate": 35}, .5),
    ("Section 5.3.3", "rq2_interventions", {"model": "gemma4-12b", "variant": "drop_10"}, {"gain": -5.83}, .006),
    ("Section 5.3.3", "rq2_interventions", {"model": "qwen3-8b", "variant": "drop_10"}, {"gain": -4.20}, .006),
    ("Section 5.3.3", "rq2_interventions", {"model": "gemma4-12b", "variant": "drop_25"}, {"gain": -9.89}, .006),
    ("Section 5.3.3", "rq2_interventions", {"model": "qwen3-8b", "variant": "drop_25"}, {"gain": -12.20}, .006),
    ("Section 5.3.3", "rq2_interventions", {"model": "gemma4-12b", "variant": "strip_symbols"}, {"n": 24}, 0),
    ("Section 5.3.3", "rq2_language_mix", {"model": "qwen3-8b", "variant": "source_stem", "benchmark": "ALL"}, {"gain": -3.78}, .006),
    ("Section 5.3.3", "rq2_language_mix", {"model": "qwen3-8b", "variant": "source_options", "benchmark": "ALL"}, {"gain": -4.60}, .006),
    ("Section 5.3.3", "rq2_language_mix", {"model": "gemma4-12b", "variant": "source_stem", "benchmark": "ALL"}, {"gain": 1.00}, .006),
    ("Section 5.3.3", "rq2_language_mix", {"model": "gemma4-12b", "variant": "source_options", "benchmark": "ALL"}, {"gain": .05}, .006),
    ("Table 6.2", "rq3_reference_routers", {"model": "gemma4-12b", "method": "pareto_tree"}, {"after": 61.53, "gain": .83, "lo": .21, "hi": 1.43, "captured": 13.5, "to_mtbp": 23.0}, .051),
    ("Table 6.2", "rq3_reference_routers", {"model": "gemma4-12b", "method": "random_forest"}, {"after": 61.76, "gain": 1.07, "lo": .53, "hi": 1.58, "captured": 17.3, "to_mtbp": 4.9}, .051),
    ("Table 6.2", "rq3_reference_routers", {"model": "qwen3-8b", "method": "pareto_tree"}, {"after": 57.02, "gain": 3.14, "lo": 2.26, "hi": 3.97, "captured": 37.5, "to_mtbp": 41.5}, .051),
    ("Table 6.2", "rq3_reference_routers", {"model": "qwen3-8b", "method": "random_forest"}, {"after": 57.05, "gain": 3.16, "lo": 2.35, "hi": 3.97, "captured": 37.8, "to_mtbp": 12.7}, .051),
    ("Table 6.2", "rq3_reference_routers", {"model": "gemma4-12b", "method": "pareto_tree"}, {"before": 60.70, "mtbp": 59.56, "oracle": 66.87}, .006),
    ("Table 6.2", "rq3_reference_routers", {"model": "qwen3-8b", "method": "pareto_tree"}, {"before": 53.89, "mtbp": 54.16, "oracle": 62.25}, .006),
    ("Table 6.2", "rq3_reference_routers", {"model": "gemma4-12b", "method": "pareto_tree"}, {"outcome_changed": 4.7}, .051),
    ("Table 6.2", "rq3_reference_routers", {"model": "gemma4-12b", "method": "random_forest"}, {"outcome_changed": 3.4}, .051),
    ("Table 6.2", "rq3_reference_routers", {"model": "qwen3-8b", "method": "pareto_tree"}, {"outcome_changed": 9.2}, .051),
    ("Table 6.2", "rq3_reference_routers", {"model": "qwen3-8b", "method": "random_forest"}, {"outcome_changed": 8.5}, .051),
    ("Table A.6", "rq3_tree_leaves", {"model": "gemma4-12b", "leaf": 2}, {"n": 1359, "dp": 38.34, "mtbp": 35.54}, .006),
    ("Table A.6", "rq3_tree_leaves", {"model": "gemma4-12b", "leaf": 3}, {"n": 1030, "dp": 48.25, "mtbp": 49.61, "rescues": 125, "harms": 111}, .006),
    ("Section 5.4.3", "rq3_prompt_only", {"model": "qwen3-8b", "regime": "bn_only", "method": "random_forest"}, {"gain": .68}, .006),
    ("Table A.7", "rq3_tree_controls", {"Model": "Gemma 4 12B", "Control": "Switching cutoff"}, {"Candidates evaluated": 19, "Baseline validation (%)": 62.61, "Improvement (pp)": 0}, .006),
    ("Table A.7", "rq3_tree_controls", {"Model": "Qwen3 8B", "Control": "Leaf size + cutoff"}, {"Candidates evaluated": 91, "Baseline validation (%)": 56.36, "Improvement (pp)": 0}, .006),
    ("Table A.7", "rq3_tree_controls", {"Model": "Qwen3 8B", "Control": "Leaf size"}, {"Candidates evaluated": 11}, 0),
    ('Table 5.1 / A.4', 'rq1_benchmarks', {'model': 'gemma4-12b', 'benchmark': 'belebele'}, {'n': 900, 'dp': 87.11, 'mtbp': 81.22, 'mtbp_minus_dp': -5.89, 'ci_low': -8.33, 'ci_high': -3.33, 'rescues': 43, 'harms': 96}, 0.006),
    ('Table 5.1 / A.4', 'rq1_benchmarks', {'model': 'gemma4-12b', 'benchmark': 'bennumeval'}, {'n': 3224, 'dp': 47.95, 'mtbp': 45.87, 'mtbp_minus_dp': -2.08, 'ci_low': -3.66, 'ci_high': -0.47, 'rescues': 328, 'harms': 395}, 0.006),
    ('Table 5.1 / A.4', 'rq1_benchmarks', {'model': 'gemma4-12b', 'benchmark': 'bluck'}, {'n': 2364, 'dp': 56.68, 'mtbp': 45.26, 'mtbp_minus_dp': -11.42, 'ci_low': -13.67, 'ci_high': -9.18, 'rescues': 271, 'harms': 541}, 0.006),
    ('Table 5.1 / A.4', 'rq1_benchmarks', {'model': 'gemma4-12b', 'benchmark': 'bnmmlu'}, {'n': 119308, 'dp': 60.04, 'mtbp': 55.08, 'mtbp_minus_dp': -4.96, 'ci_low': -5.25, 'ci_high': -4.67, 'rescues': 12439, 'harms': 18356}, 0.006),
    ('Table 5.1 / A.4', 'rq1_benchmarks', {'model': 'qwen3-8b', 'benchmark': 'belebele'}, {'n': 900, 'dp': 76.11, 'mtbp': 77.56, 'mtbp_minus_dp': 1.44, 'ci_low': -1.56, 'ci_high': 4.44, 'rescues': 98, 'harms': 85}, 0.006),
    ('Table 5.1 / A.4', 'rq1_benchmarks', {'model': 'qwen3-8b', 'benchmark': 'bennumeval'}, {'n': 3224, 'dp': 35.17, 'mtbp': 31.48, 'mtbp_minus_dp': -3.69, 'ci_low': -5.24, 'ci_high': -2.17, 'rescues': 284, 'harms': 403}, 0.006),
    ('Table 5.1 / A.4', 'rq1_benchmarks', {'model': 'qwen3-8b', 'benchmark': 'bluck'}, {'n': 2364, 'dp': 44.37, 'mtbp': 38.75, 'mtbp_minus_dp': -5.63, 'ci_low': -7.98, 'ci_high': -3.3, 'rescues': 348, 'harms': 481}, 0.006),
    ('Table 5.1 / A.4', 'rq1_benchmarks', {'model': 'qwen3-8b', 'benchmark': 'bnmmlu'}, {'n': 119308, 'dp': 53.67, 'mtbp': 52.45, 'mtbp_minus_dp': -1.22, 'ci_low': -1.52, 'ci_high': -0.91, 'rescues': 16382, 'harms': 17834}, 0.006),
    ('Table 5.1 / A.4', 'rq1_benchmarks', {'model': 'tiny-aya-fire', 'benchmark': 'belebele'}, {'n': 900, 'dp': 40.11, 'mtbp': 63.22, 'mtbp_minus_dp': 23.11, 'ci_low': 19.11, 'ci_high': 27.11, 'rescues': 301, 'harms': 93}, 0.006),
    ('Table 5.1 / A.4', 'rq1_benchmarks', {'model': 'tiny-aya-fire', 'benchmark': 'bennumeval'}, {'n': 3224, 'dp': 12.44, 'mtbp': 18.08, 'mtbp_minus_dp': 5.65, 'ci_low': 4.43, 'ci_high': 6.86, 'rescues': 300, 'harms': 118}, 0.006),
    ('Table 5.1 / A.4', 'rq1_benchmarks', {'model': 'tiny-aya-fire', 'benchmark': 'bluck'}, {'n': 2364, 'dp': 27.79, 'mtbp': 29.78, 'mtbp_minus_dp': 1.99, 'ci_low': -0.3, 'ci_high': 4.22, 'rescues': 400, 'harms': 353}, 0.006),
    ('Table 5.1 / A.4', 'rq1_benchmarks', {'model': 'tiny-aya-fire', 'benchmark': 'bnmmlu'}, {'n': 119308, 'dp': 32.23, 'mtbp': 43.85, 'mtbp_minus_dp': 11.62, 'ci_low': 11.28, 'ci_high': 11.95, 'rescues': 28155, 'harms': 14296}, 0.006),
    ('Table 5.1 / A.4', 'rq1_benchmarks', {'model': 'claude-haiku-4.5', 'benchmark': 'belebele'}, {'n': 900, 'dp': 88.33, 'mtbp': 82.33, 'mtbp_minus_dp': -6, 'ci_low': -8.34, 'ci_high': -3.56, 'rescues': 37, 'harms': 91}, 0.006),
    ('Table 5.1 / A.4', 'rq1_benchmarks', {'model': 'claude-haiku-4.5', 'benchmark': 'bennumeval'}, {'n': 3224, 'dp': 57.26, 'mtbp': 50, 'mtbp_minus_dp': -7.26, 'ci_low': -8.87, 'ci_high': -5.61, 'rescues': 268, 'harms': 502}, 0.006),
    ('Table 5.1 / A.4', 'rq1_benchmarks', {'model': 'claude-haiku-4.5', 'benchmark': 'bluck'}, {'n': 2364, 'dp': 66.33, 'mtbp': 49.03, 'mtbp_minus_dp': -17.3, 'ci_low': -19.59, 'ci_high': -15.1, 'rescues': 215, 'harms': 624}, 0.006),
    ('Table 5.1', 'rq1_benchmarks', {'model': 'gemma4-12b', 'benchmark': 'bnmmlu'}, {'available_gain': 10.43}, 0.006),
    ('Table 5.1', 'rq1_benchmarks', {'model': 'gemma4-12b', 'benchmark': 'bluck'}, {'available_gain': 11.46}, 0.006),
    ('Table 5.1', 'rq1_benchmarks', {'model': 'gemma4-12b', 'benchmark': 'bennumeval'}, {'available_gain': 10.17}, 0.006),
    ('Table 5.1', 'rq1_benchmarks', {'model': 'gemma4-12b', 'benchmark': 'belebele'}, {'available_gain': 4.78}, 0.006),
    ('Table 5.1', 'rq1_benchmarks', {'model': 'qwen3-8b', 'benchmark': 'bnmmlu'}, {'available_gain': 13.73}, 0.006),
    ('Table 5.1', 'rq1_benchmarks', {'model': 'qwen3-8b', 'benchmark': 'bluck'}, {'available_gain': 14.72}, 0.006),
    ('Table 5.1', 'rq1_benchmarks', {'model': 'qwen3-8b', 'benchmark': 'bennumeval'}, {'available_gain': 8.81}, 0.006),
    ('Table 5.1', 'rq1_benchmarks', {'model': 'qwen3-8b', 'benchmark': 'belebele'}, {'available_gain': 10.89}, 0.006),
    ('Table 5.1', 'rq1_benchmarks', {'model': 'tiny-aya-fire', 'benchmark': 'bnmmlu'}, {'available_gain': 23.6}, 0.006),
    ('Table 5.1', 'rq1_benchmarks', {'model': 'tiny-aya-fire', 'benchmark': 'bluck'}, {'available_gain': 16.92}, 0.006),
    ('Table 5.1', 'rq1_benchmarks', {'model': 'tiny-aya-fire', 'benchmark': 'bennumeval'}, {'available_gain': 9.31}, 0.006),
    ('Table 5.1', 'rq1_benchmarks', {'model': 'tiny-aya-fire', 'benchmark': 'belebele'}, {'available_gain': 33.44}, 0.006),
    ('Table 5.1', 'rq1_benchmarks', {'model': 'claude-haiku-4.5', 'benchmark': 'bluck'}, {'available_gain': 9.09}, 0.006),
    ('Table 5.1', 'rq1_benchmarks', {'model': 'claude-haiku-4.5', 'benchmark': 'bennumeval'}, {'available_gain': 8.31}, 0.006),
    ('Table 5.1', 'rq1_benchmarks', {'model': 'claude-haiku-4.5', 'benchmark': 'belebele'}, {'available_gain': 4.11}, 0.006),
    ('Table A.1', 'rq1_benchmarks', {'model': 'gemma4-12b', 'benchmark': 'belebele'}, {'oracle': 91.89}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'gemma4-12b', 'benchmark': 'belebele'}, {'n': 481, 'dp': 86.07, 'mtbp': 80.25, 'oracle': 90.85, 'available_gain': 4.78}, 0.006),
    ('Table A.1', 'rq1_benchmarks', {'model': 'gemma4-12b', 'benchmark': 'bennumeval'}, {'oracle': 58.13}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'gemma4-12b', 'benchmark': 'bennumeval'}, {'n': 2693, 'dp': 45.45, 'mtbp': 44, 'oracle': 56.15, 'available_gain': 10.69}, 0.006),
    ('Table A.1', 'rq1_benchmarks', {'model': 'gemma4-12b', 'benchmark': 'bluck'}, {'oracle': 68.15}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'gemma4-12b', 'benchmark': 'bluck'}, {'n': 339, 'dp': 58.7, 'mtbp': 42.77, 'oracle': 67.55, 'available_gain': 8.85}, 0.006),
    ('Table A.1', 'rq1_benchmarks', {'model': 'gemma4-12b', 'benchmark': 'bnmmlu'}, {'oracle': 70.46}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'gemma4-12b', 'benchmark': 'bnmmlu'}, {'n': 6971, 'dp': 60.58, 'mtbp': 55.97, 'oracle': 70.82, 'available_gain': 10.24}, 0.006),
    ('Table A.1', 'rq1_benchmarks', {'model': 'qwen3-8b', 'benchmark': 'belebele'}, {'oracle': 87}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'qwen3-8b', 'benchmark': 'belebele'}, {'n': 481, 'dp': 73.6, 'mtbp': 73.39, 'oracle': 83.78, 'available_gain': 10.19}, 0.006),
    ('Table A.1', 'rq1_benchmarks', {'model': 'qwen3-8b', 'benchmark': 'bennumeval'}, {'oracle': 43.98}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'qwen3-8b', 'benchmark': 'bennumeval'}, {'n': 2693, 'dp': 32.6, 'mtbp': 28.37, 'oracle': 41, 'available_gain': 8.39}, 0.006),
    ('Table A.1', 'rq1_benchmarks', {'model': 'qwen3-8b', 'benchmark': 'bluck'}, {'oracle': 59.09}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'qwen3-8b', 'benchmark': 'bluck'}, {'n': 339, 'dp': 43.66, 'mtbp': 43.07, 'oracle': 62.24, 'available_gain': 18.58}, 0.006),
    ('Table A.1', 'rq1_benchmarks', {'model': 'qwen3-8b', 'benchmark': 'bnmmlu'}, {'oracle': 67.4}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'qwen3-8b', 'benchmark': 'bnmmlu'}, {'n': 6971, 'dp': 53.97, 'mtbp': 54.55, 'oracle': 68.58, 'available_gain': 14.62}, 0.006),
    ('Table A.1', 'rq1_benchmarks', {'model': 'tiny-aya-fire', 'benchmark': 'belebele'}, {'oracle': 73.56}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'tiny-aya-fire', 'benchmark': 'belebele'}, {'n': 481, 'dp': 36.59, 'mtbp': 63.83, 'oracle': 72.14, 'available_gain': 35.55}, 0.006),
    ('Table A.1', 'rq1_benchmarks', {'model': 'tiny-aya-fire', 'benchmark': 'bennumeval'}, {'oracle': 21.74}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'tiny-aya-fire', 'benchmark': 'bennumeval'}, {'n': 2693, 'dp': 9.73, 'mtbp': 15.26, 'oracle': 18.08, 'available_gain': 8.35}, 0.006),
    ('Table A.1', 'rq1_benchmarks', {'model': 'tiny-aya-fire', 'benchmark': 'bluck'}, {'oracle': 44.71}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'tiny-aya-fire', 'benchmark': 'bluck'}, {'n': 339, 'dp': 33.04, 'mtbp': 35.99, 'oracle': 53.69, 'available_gain': 20.65}, 0.006),
    ('Table A.1', 'rq1_benchmarks', {'model': 'tiny-aya-fire', 'benchmark': 'bnmmlu'}, {'oracle': 55.83}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'tiny-aya-fire', 'benchmark': 'bnmmlu'}, {'n': 6971, 'dp': 32.25, 'mtbp': 44.43, 'oracle': 55.77, 'available_gain': 23.53}, 0.006),
    ('Table A.1', 'rq1_benchmarks', {'model': 'claude-haiku-4.5', 'benchmark': 'belebele'}, {'oracle': 92.44}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'claude-haiku-4.5', 'benchmark': 'belebele'}, {'n': 481, 'dp': 84.41, 'mtbp': 80.25, 'oracle': 89.4, 'available_gain': 4.99}, 0.006),
    ('Table A.1', 'rq1_benchmarks', {'model': 'claude-haiku-4.5', 'benchmark': 'bennumeval'}, {'oracle': 65.57}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'claude-haiku-4.5', 'benchmark': 'bennumeval'}, {'n': 2714, 'dp': 55.82, 'mtbp': 48.93, 'oracle': 64.78, 'available_gain': 8.95}, 0.006),
    ('Table A.1', 'rq1_benchmarks', {'model': 'claude-haiku-4.5', 'benchmark': 'bluck'}, {'oracle': 75.42}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'claude-haiku-4.5', 'benchmark': 'bluck'}, {'n': 340, 'dp': 63.24, 'mtbp': 49.41, 'oracle': 73.53, 'available_gain': 10.29}, 0.006),
    ('Table A.1', 'appendix_cleaned_rq1', {'model': 'claude-haiku-4.5', 'benchmark': 'bnmmlu'}, {'n': 6989, 'dp': 69.14, 'mtbp': 57.96, 'oracle': 76.13, 'available_gain': 7}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'World facts & current affairs'}, {'gemma4-12b': 2.42, 'qwen3-8b': 3.16, 'tiny-aya-fire': 20.08}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'World facts & current affairs'}, {'delta': 8.55}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'General science'}, {'gemma4-12b': -5.06, 'qwen3-8b': -0.2, 'tiny-aya-fire': 21.1}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'General science'}, {'delta': 5.28}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Business & economics'}, {'gemma4-12b': -5.57, 'qwen3-8b': -0.22, 'tiny-aya-fire': 15.66}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Business & economics'}, {'delta': 3.29}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Chemistry'}, {'gemma4-12b': -2.44, 'qwen3-8b': 0.18, 'tiny-aya-fire': 7.02, 'claude-haiku-4.5': 8.13}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Chemistry'}, {'delta': 3.22}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Biology & agriculture'}, {'gemma4-12b': -4.28, 'qwen3-8b': -0.05, 'tiny-aya-fire': 13.97}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Biology & agriculture'}, {'delta': 3.21}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Passage comprehension'}, {'gemma4-12b': -5.89, 'qwen3-8b': 1.44, 'tiny-aya-fire': 23.11, 'claude-haiku-4.5': -6}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Passage comprehension'}, {'delta': 3.17}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Geography & resources'}, {'gemma4-12b': 1.75, 'qwen3-8b': 3.97, 'tiny-aya-fire': 5.56, 'claude-haiku-4.5': -1.63}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Geography & resources'}, {'delta': 2.41}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Civics, law & governance'}, {'gemma4-12b': -5.15, 'qwen3-8b': 3.5, 'tiny-aya-fire': 12.24, 'claude-haiku-4.5': -3.5}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Civics, law & governance'}, {'delta': 1.77}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Computing'}, {'gemma4-12b': 0.59, 'qwen3-8b': -1.96, 'tiny-aya-fire': 8.07, 'claude-haiku-4.5': 0}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Computing'}, {'delta': 1.67}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Psychology & social welfare'}, {'gemma4-12b': -4.27, 'qwen3-8b': -2.08, 'tiny-aya-fire': 10.55}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Psychology & social welfare'}, {'delta': 1.4}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Quantitative comparison'}, {'gemma4-12b': -2.25, 'qwen3-8b': 1, 'tiny-aya-fire': 8.75, 'claude-haiku-4.5': -2.25}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Quantitative comparison'}, {'delta': 1.31}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Physics'}, {'gemma4-12b': -1.58, 'qwen3-8b': -0.94, 'tiny-aya-fire': 8.44, 'claude-haiku-4.5': -3.3}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Physics'}, {'delta': 0.65}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Religion & ethics'}, {'gemma4-12b': -6.24, 'qwen3-8b': -3.08, 'tiny-aya-fire': 8.67}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Religion & ethics'}, {'delta': -0.22}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'History & cultural knowledge'}, {'gemma4-12b': -0.24, 'qwen3-8b': 2.1, 'tiny-aya-fire': 6.86, 'claude-haiku-4.5': -11.11}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'History & cultural knowledge'}, {'delta': -0.6}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Probability & statistics'}, {'gemma4-12b': -13.64, 'qwen3-8b': -4.19, 'tiny-aya-fire': 10.94, 'claude-haiku-4.5': 2.82}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Probability & statistics'}, {'delta': -1.02}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Mathematics'}, {'gemma4-12b': -3.69, 'qwen3-8b': -5.87, 'tiny-aya-fire': 10.93, 'claude-haiku-4.5': -11.49}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Mathematics'}, {'delta': -2.53}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Quantitative entailment'}, {'gemma4-12b': -8.71, 'qwen3-8b': 3.06, 'tiny-aya-fire': 3.29, 'claude-haiku-4.5': -9.18}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Quantitative entailment'}, {'delta': -2.88}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Arithmetic word problems'}, {'gemma4-12b': -0.24, 'qwen3-8b': -6.3, 'tiny-aya-fire': 5.42, 'claude-haiku-4.5': -10.54}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Arithmetic word problems'}, {'delta': -2.92}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Logic concepts & inference'}, {'gemma4-12b': -11.26, 'qwen3-8b': -7.94, 'tiny-aya-fire': 6.83}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Logic concepts & inference'}, {'delta': -4.13}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Literature & poetry'}, {'gemma4-12b': -2.58, 'qwen3-8b': -4.42, 'tiny-aya-fire': 6.29, 'claude-haiku-4.5': -22.22}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Literature & poetry'}, {'delta': -5.73}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Idioms & proverbs'}, {'gemma4-12b': -14.19, 'qwen3-8b': -4.59, 'tiny-aya-fire': 1.86, 'claude-haiku-4.5': -15.08}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Idioms & proverbs'}, {'delta': -8}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Spelling, letters & sound'}, {'gemma4-12b': -13.02, 'qwen3-8b': -8.38, 'tiny-aya-fire': 0.12, 'claude-haiku-4.5': -19.08}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Spelling, letters & sound'}, {'delta': -10.09}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Mixed Bengali language'}, {'gemma4-12b': -15.34, 'qwen3-8b': -9.24, 'tiny-aya-fire': -1.93, 'claude-haiku-4.5': -28.57}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Mixed Bengali language'}, {'delta': -13.77}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Vocabulary & lexical meaning'}, {'gemma4-12b': -18.35, 'qwen3-8b': -15.66, 'tiny-aya-fire': 4.16, 'claude-haiku-4.5': -27.16}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Vocabulary & lexical meaning'}, {'delta': -14.25}, 0.006),
    ('Table A.5', 'rq1_categories_per_model', {'family': 'Grammar & word formation'}, {'gemma4-12b': -12.84, 'qwen3-8b': -18.93, 'tiny-aya-fire': 0.76, 'claude-haiku-4.5': -28.57}, 0.006),
    ('Table A.5', 'rq1_categories', {'family': 'Grammar & word formation'}, {'delta': -14.89}, 0.006),
    ('Table 6.3', 'rq3_per_benchmark', {'model': 'gemma4-12b', 'benchmark': 'belebele'}, {'n': 180, 'dp': 86.11, 'mtbp': 88.33, 'tree': 86.11, 'forest': 86.67, 'oracle': 92.22}, 0.006),
    ('Table 6.3', 'rq3_per_benchmark', {'model': 'gemma4-12b', 'benchmark': 'bennumeval'}, {'n': 93, 'dp': 82.8, 'mtbp': 78.49, 'tree': 83.87, 'forest': 82.8, 'oracle': 90.32}, 0.006),
    ('Table 6.3', 'rq3_per_benchmark', {'model': 'gemma4-12b', 'benchmark': 'bluck'}, {'n': 467, 'dp': 54.18, 'mtbp': 52.68, 'tree': 53.75, 'forest': 54.6, 'oracle': 59.1}, 0.006),
    ('Table 6.3', 'rq3_per_benchmark', {'model': 'gemma4-12b', 'benchmark': 'bnmmlu'}, {'n': 3944, 'dp': 59.79, 'mtbp': 58.62, 'tree': 60.8, 'forest': 60.98, 'oracle': 66.08}, 0.006),
    ('Table 6.3', 'rq3_per_benchmark', {'model': 'qwen3-8b', 'benchmark': 'belebele'}, {'n': 180, 'dp': 71.67, 'mtbp': 78.89, 'tree': 81.11, 'forest': 81.11, 'oracle': 85}, 0.006),
    ('Table 6.3', 'rq3_per_benchmark', {'model': 'qwen3-8b', 'benchmark': 'bennumeval'}, {'n': 93, 'dp': 69.89, 'mtbp': 70.97, 'tree': 81.72, 'forest': 81.72, 'oracle': 87.1}, 0.006),
    ('Table 6.3', 'rq3_per_benchmark', {'model': 'qwen3-8b', 'benchmark': 'bluck'}, {'n': 467, 'dp': 42.4, 'mtbp': 44.33, 'tree': 45.61, 'forest': 44.54, 'oracle': 50.75}, 0.006),
    ('Table 6.3', 'rq3_per_benchmark', {'model': 'qwen3-8b', 'benchmark': 'bnmmlu'}, {'n': 3944, 'dp': 54.06, 'mtbp': 53.8, 'tree': 56.69, 'forest': 56.85, 'oracle': 61.99}, 0.006),
]

SUPPLEMENTARY = [
    ("Earlier draft; patterns, now Figure 5.4", "rq2_automatic_patterns", {"pattern": "Numbers changed", "model": "gemma4-12b", "present": False}, {"fail_rate": 12}, .5),
    ("Earlier draft; patterns, now Figure 5.4", "rq2_automatic_patterns", {"pattern": "Math symbols changed", "model": "gemma4-12b", "present": False}, {"fail_rate": 12}, .5),
    ("Earlier draft; controlled errors, now Figure 5.5", "rq2_interventions", {"model": "gemma4-12b", "variant": "drop_10"}, {"lo": -8.40, "hi": -3.38}, .006),
    ("Earlier draft; controlled errors, now Figure 5.5", "rq2_interventions", {"model": "qwen3-8b", "variant": "drop_10"}, {"lo": -6.78, "hi": -1.63}, .006),
    ("Earlier draft; controlled errors, now Figure 5.5", "rq2_interventions", {"model": "gemma4-12b", "variant": "drop_25"}, {"lo": -13.01, "hi": -6.64}, .006),
    ("Earlier draft; controlled errors, now Figure 5.5", "rq2_interventions", {"model": "qwen3-8b", "variant": "drop_25"}, {"lo": -15.45, "hi": -8.81}, .006),
    ("Earlier draft, Section 5.4.3", "rq3_prompt_only", {"model": "gemma4-12b", "regime": "bn_only", "method": "random_forest"}, {"gain": .47, "lo": -.09, "hi": .98}, .006),
    ("Earlier draft, Section 5.4.3", "rq3_prompt_only", {"model": "qwen3-8b", "regime": "bn_only", "method": "random_forest"}, {"lo": .04, "hi": 1.39}, .006),
    ("Earlier draft, Section 5.4.3", "rq3_prompt_only", {"model": "gemma4-12b", "regime": "bn_en", "method": "random_forest"}, {"gain": .26, "lo": -.30, "hi": .81}, .006),
    ("Earlier draft, Section 5.4.3", "rq3_prompt_only", {"model": "qwen3-8b", "regime": "bn_en", "method": "random_forest"}, {"gain": .13, "lo": -.28, "hi": .56}, .006),
    ("Earlier draft, Section 5.4.3", "rq3_cleaned", {"model": "gemma4-12b", "method": "pareto_tree"}, {"n": 1544, "gain": 2.40}, .006),
    ("Earlier draft, Section 5.4.3", "rq3_cleaned", {"model": "qwen3-8b", "method": "pareto_tree"}, {"gain": 5.76}, .006),
    ("Earlier draft, Section 5.4.3", "rq3_task_cutoffs", {"model": "gemma4-12b", "router": "pareto_tree", "before_arm": "reference", "after_arm": "task_cutoffs"}, {"gain": -.17}, .006),
]

SUPPLEMENTARY_SUMMARY = [
    ("Earlier draft, Section 5.3.2", ["rq2_roundtrip", "generated"], 2999),
]

FEATURES = [
    ("Add NLP preservation checks", "Random forest", "+0.09 [-0.00, +0.19]", "+0.02 [-0.11, +0.15]"),
    ("Add source complexity", "Random forest", "-0.21 [-0.43, +0.00]", "-0.15 [-0.45, +0.15]"),
    ("Add translation artifacts", "Random forest", "-0.36 [-0.60, -0.13]", "-0.06 [-0.36, +0.26]"),
    ("Add complexity + artifacts", "Random forest", "-0.51 [-0.81, -0.23]", "-0.09 [-0.38, +0.23]"),
    ("Add back-translation", "Random forest", "-0.80 [-1.73, +0.00]", "+0.00 [-1.74, +1.87]"),
    ("Filter BT + add NLP checks", "Random forest", "+0.00 [+0.00, +0.00]", "+0.27 [-1.60, +2.13]"),
] + [(change, "Decision tree", "+0.00 [+0.00, +0.00]", "+0.00 [+0.00, +0.00]") for change in
     ["Add NLP preservation checks", "Add back-translation", "Add complexity + artifacts", "Add source complexity",
      "Add translation artifacts", "Filter BT + add NLP checks"]]

SUMMARY = [
    ("Section 5.3.2", ["rq2_clean_translation_items", "total"], 2095), ("Section 5.3.2", ["rq2_roundtrip", "sample"], 3000),
    ("Section 5.3.2", ["rq2_roundtrip", "usable"], 2070),
    ("Section 5.3.1", ["rq2_meaning_agreement"], 68.0),
    ("Section 5.3.1", ["rq2_human_composition", "belebele"], 13), ("Section 5.3.1", ["rq2_human_composition", "bnmmlu"], 13),
    ("Section 5.3.1", ["rq2_human_composition", "bluck"], 12), ("Section 5.3.1", ["rq2_human_composition", "bennumeval"], 12),
    ("Table A.6", ["rq3_routed", "gemma4-12b", "routed"], 1030), ("Table A.6", ["rq3_routed", "gemma4-12b", "rescues"], 125),
    ("Table A.6", ["rq3_routed", "gemma4-12b", "harms"], 111), ("Table A.6", ["rq3_routed", "qwen3-8b", "routed"], 1963),
    ("Table A.6", ["rq3_routed", "qwen3-8b", "rescues"], 268), ("Table A.6", ["rq3_routed", "qwen3-8b", "harms"], 139),
    ("Table A.6", ["rq3_agreement_reliability", "n"], 2709), ("Table A.6", ["rq3_agreement_reliability", "dp"], 73.61),
    ("Table A.6", ["rq3_agreement_reliability", "mtbp"], 68.11),
]


def table_checks(entries, tables):
    failures, checked = [], 0
    for source, name, where, expected, tolerance in entries:
        if name not in tables:
            tables[name] = pd.read_csv(RESULTS / "tables" / f"{name}.csv")
        frame = tables[name]
        if name == "rq3_split":
            frame = frame.set_index(frame.columns[0]).loc[[where["split"]]]
        else:
            for column, value in where.items():
                frame = frame[frame[column].astype(str) == str(value)]
        if len(frame) != 1:
            failures.append((source, name, where, "row not found"))
            continue
        row = frame.iloc[0]
        for column, value in expected.items():
            checked += 1
            if abs(float(row[column]) - value) > tolerance + 1e-9:
                failures.append((source, name, where, column, float(row[column]), value))
    return checked, failures


def summary_checks(entries, summary):
    failures = []
    for source, path, value in entries:
        found = summary
        for part in path:
            found = found[part]
        if abs(float(found) - value) > (.006 if isinstance(value, float) and not value.is_integer() else 1e-6):
            failures.append((source, path, found, value))
    return len(entries), failures


def check():
    tables = {}
    checked, failures = table_checks(THESIS, tables)
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    count, found = summary_checks(SUMMARY, summary)
    checked, failures = checked + count, failures + found
    families = pd.read_csv(RESULTS / "tables" / "rq3_feature_families.csv").set_index(["Feature change", "Router"])
    for change, router, gemma, qwen in FEATURES:
        checked += 2
        found = families.loc[(change, router)]
        for column, value in [("Gemma gain (pp) [95% CI]", gemma), ("Qwen gain (pp) [95% CI]", qwen)]:
            if found[column] != value:
                failures.append(("Table 5.5 / A.7", change, router, found[column], value))
    for name in ["rq3_saved_router_check"]:
        check = pd.read_csv(RESULTS / "tables" / f"{name}.csv").dropna(subset=["matches_stored_routes"])
        checked += 1
        if not check.matches_stored_routes.astype(bool).all():
            failures.append(("Saved routers", "stored test routes differ"))
    return checked, failures


def supplementary():
    checked, failures = table_checks(SUPPLEMENTARY, {})
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    count, found = summary_checks(SUPPLEMENTARY_SUMMARY, summary)
    return checked + count, failures + found


def main():
    checked, failures = check()
    for failure in failures:
        print("MISMATCH", failure)
    print(f"{checked - len(failures)}/{checked} thesis values reproduced")
    extra, extra_failures = supplementary()
    print("supplementary checks (values not printed in the final thesis)")
    for failure in extra_failures:
        print("MISMATCH", failure)
    print(f"{extra - len(extra_failures)}/{extra} supplementary checks passed")
    sys.exit(1 if failures or extra_failures else 0)


if __name__ == "__main__":
    main()
