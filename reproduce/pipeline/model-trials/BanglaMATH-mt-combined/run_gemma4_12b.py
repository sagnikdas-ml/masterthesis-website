from pathlib import Path
from run_banglamath_experiment import ExperimentConfig, run_experiment

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    run_experiment(ExperimentConfig("gemma4-12b", "google/gemma-4-12B-it", HERE / "data/banglamath_sarvam_validated_sample_50.csv", HERE / "runs/gemma4_12b_results.csv", batch_size=2))
