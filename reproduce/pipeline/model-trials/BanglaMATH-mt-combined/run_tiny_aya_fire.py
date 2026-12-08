from pathlib import Path
from run_banglamath_experiment import ExperimentConfig, run_experiment

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    run_experiment(ExperimentConfig("tiny-aya-fire", "CohereLabs/tiny-aya-fire", HERE / "data/banglamath_sarvam_validated_sample_50.csv", HERE / "runs/tiny_aya_fire_results.csv", batch_size=8))
