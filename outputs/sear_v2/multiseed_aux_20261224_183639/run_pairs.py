import sys
import os
import json
import shutil
import hashlib
import subprocess
import statistics
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = Path("outputs/sear_v2")

SRC = ROOT / "pilot_chsims_seed42_20261224_181519"
CTRL = ROOT / "control_chsims_seed42_20261224_182736"

source = (SRC / "train_pilot.py").read_text()
manifest = json.loads((SRC / "manifest.json").read_text())

assert hashlib.sha256(
    (SRC / "train_pilot.py").read_bytes()
).hexdigest() == manifest["script_sha256"]

assert hashlib.sha256(
    Path("models/bert_tav_regression.py").read_bytes()
).hexdigest() == manifest["base_model_source_sha256"]

assert (CTRL / "train_control.py").read_text() == (
    source.replace("AUX_WEIGHT = 0.1", "AUX_WEIGHT = 0.0")
)

free = shutil.disk_usage(OUT).free / 1024**3
print(f"Free disk space: {free:.2f} GB", flush=True)
assert free >= 18, "Insufficient checkpoint storage"

results = {
    "42": {
        "aux": json.loads((SRC / "metrics.json").read_text()),
        "control": json.loads((CTRL / "metrics.json").read_text())
    }
}

for seed in [1, 12, 111, 2026]:

    results[str(seed)] = {}

    for name, weight in [("control", 0.0), ("aux", 0.1)]:

        run = OUT / f"seed_{seed}_{name}"
        run.mkdir(exist_ok=False)

        s = source

        assert s.count("SEED = 42") == 1
        assert s.count("AUX_WEIGHT = 0.1") == 1

        s = s.replace("SEED = 42", f"SEED = {seed}")
        s = s.replace("AUX_WEIGHT = 0.1", f"AUX_WEIGHT = {weight}")

        # Remove the seed-42-specific historical comparison.
        old = '''    "old_B0_seed42_validation_mae": 0.4278007155843896,
    "mae_improvement_vs_old_B0": (
        0.4278007155843896 - best_mae
    ),
'''
        assert s.count(old) == 1
        s = s.replace(old, "")

        script = run / "train_pair.py"
        compile(s, str(script), "exec")
        script.write_text(s)

        print(
            f"\n===== SEED {seed} | {name} =====",
            flush=True
        )

        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")

        with (run / "run.log").open("x") as log:

            proc = subprocess.Popen(
                [sys.executable, "-u", str(script)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env
            )

            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()

            assert proc.wait() == 0, str(run)

        for file in [
            "best_checkpoint.pt",
            "last_checkpoint.pt",
            "metrics.json",
            "manifest.json",
            "training_log.csv",
            "validation_predictions.csv"
        ]:
            p = run / file
            assert p.is_file() and p.stat().st_size > 0, str(p)

        metrics = json.loads(
            (run / "metrics.json").read_text()
        )

        assert metrics["test_evaluated"] is False

        results[str(seed)][name] = metrics

        tmp = OUT / "progress.json.tmp"
        tmp.write_text(json.dumps(results, indent=2))
        tmp.replace(OUT / "progress.json")

print("\n===== FINAL FIVE-SEED COMPARISON =====")

aggregate = {}

for metric in ["mae", "corr", "acc2", "f1"]:

    aggregate[metric] = {}

    for name in ["control", "aux"]:

        values = [
            results[str(seed)][name]["validation"][metric]
            for seed in [1, 12, 42, 111, 2026]
        ]

        mean = statistics.mean(values)
        sd = statistics.stdev(values)

        aggregate[metric][name] = {
            "mean": mean,
            "std": sd
        }

        print(
            f"{metric:8s} {name:8s} "
            f"{mean:.6f} +/- {sd:.6f}"
        )

gains = []

print("\n===== PAIRED MAE IMPROVEMENTS =====")

for seed in [1, 12, 42, 111, 2026]:

    control = results[str(seed)]["control"]["validation"]["mae"]
    aux = results[str(seed)]["aux"]["validation"]["mae"]

    gain = control - aux
    gains.append(gain)

    print(f"seed={seed}: {gain:+.6f}")

summary = {
    "dataset": "CH-SIMS",
    "split": "validation",
    "per_seed": results,
    "aggregate": aggregate,
    "mean_paired_mae_gain": statistics.mean(gains),
    "improved_seeds": sum(g > 0 for g in gains),
    "test_evaluated": False
}

with (OUT / "multiseed_summary.json").open("x") as f:
    json.dump(summary, f, indent=2)

print("Mean MAE gain:", statistics.mean(gains))
print("Improved seeds:", sum(g > 0 for g in gains), "/ 5")
print("SAVED:", OUT)
print("NO TEST-BASED MODEL SELECTION")
