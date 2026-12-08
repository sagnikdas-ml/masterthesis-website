from pathlib import Path
from run_banglamath_experiment import ExperimentConfig, run_experiment

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    run_experiment(ExperimentConfig("qwen3-8b", "Qwen/Qwen3-8B", HERE / "data/banglamath_sarvam_validated_sample_50.csv", HERE / "runs/qwen3_8b_results.csv", batch_size=8))
