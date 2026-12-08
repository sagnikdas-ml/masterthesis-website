from pathlib import Path
from run_bnmmlu_experiment import ExperimentConfig, run_experiment

HERE = Path(__file__).resolve().parent
MODEL_ID = "CohereLabs/tiny-aya-fire"
INPUT_CSV = HERE / "data/bnmmlu_full_sample_20000.csv"
OUTPUT_PATH = HERE / "runs/tiny_aya_fire_bnmmlu_results20k.csv"
BATCH_SIZE = 8
TRANSLATION_BATCH_SIZE = 8
MAX_NEW_TOKENS = 8
RESUME = True

if __name__ == "__main__":
    run_experiment(ExperimentConfig("tiny-aya-fire", MODEL_ID, INPUT_CSV, OUTPUT_PATH, BATCH_SIZE, TRANSLATION_BATCH_SIZE, MAX_NEW_TOKENS, resume=RESUME))
