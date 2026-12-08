from pathlib import Path

from run_bennumeval_experiment import ExperimentConfig, run_experiment

HERE = Path(__file__).resolve().parent
MODEL_ID = "google/gemma-4-12B-it"
OUTPUT_DIR = HERE / "runs" / "gemma4-12b"
BATCH_SIZE = 2
TRANSLATION_BATCH_SIZE = 8
MAX_NEW_TOKENS = 16
RESUME = True

if __name__ == "__main__":
    run_experiment(ExperimentConfig("gemma4-12b", MODEL_ID, OUTPUT_DIR, batch_size=BATCH_SIZE, translation_batch_size=TRANSLATION_BATCH_SIZE, max_new_tokens=MAX_NEW_TOKENS, resume=RESUME))
