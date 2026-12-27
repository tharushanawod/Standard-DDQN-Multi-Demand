"""Exercise real training and resume with small in-memory test settings."""
import csv
import tempfile
from pathlib import Path

import config as C


def main():
    C.EVALUATION_BUDGET = 5
    C.BATCH_SIZE = 4
    C.WARMUP_STEPS = 8
    C.BUFFER_CAPACITY = 256
    C.EPSILON_START = 0.3
    C.EPSILON_DECAY_EPISODES = 3

    import torch
    import train

    with tempfile.TemporaryDirectory() as temp:
        C.RESULTS_DIR = Path(temp)

        def run(name, episodes, resume=False):
            args = ["--run-name", name, "--episodes", str(episodes), "--seed", "43",
                    "--reward", "R3", "--variant", "combined", "--eval-every", "1"]
            train.main(args + (["--resume"] if resume else []))
            return torch.load(C.RESULTS_DIR / name / "checkpoint.pth",
                              map_location="cpu", weights_only=True)

        first = run("split", 1)
        resumed = run("split", 2, True)
        assert resumed["episode"] == 2 and resumed["learning_steps"] > first["learning_steps"]
        control = run("control", 2)
        assert resumed["environment_steps"] == control["environment_steps"]
        assert resumed["learning_steps"] == control["learning_steps"]
        assert resumed["agent_rng"] == control["agent_rng"]
        for key in ("online", "target"):
            for name, value in control[key].items():
                torch.testing.assert_close(resumed[key][name], value, atol=0, rtol=0)
        with (C.RESULTS_DIR / "split" / "training_history.csv").open() as f:
            history = list(csv.DictReader(f))
        assert len(history) == 2
        if hasattr(C, "M3_GUIDANCE"):
            for key in ("random_steps", "greedy_steps", "m3_steps"):
                assert sum(int(row[key]) for row in history) > 0
            assert any(int(row["m3_probes"]) > int(row["m3_steps"]) for row in history)
        print("PASS: training, replay, learning and deterministic resume")


if __name__ == "__main__":
    main()
