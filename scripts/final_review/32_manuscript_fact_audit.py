import ast
import glob
import json
import pickle
import platform
import re
import subprocess
from pathlib import Path

ROOT = Path("/home/insuper/CSER-Net")

def banner(x):
    print("\n" + "=" * 90)
    print(x)
    print("=" * 90)

def show_defs(path, names=None):
    p = ROOT / path
    banner(path)
    if not p.exists():
        print("MISSING")
        return
    text = p.read_text(encoding="utf-8")
    try:
        tree = ast.parse(text)
    except Exception as e:
        print("AST ERROR:", e)
        return
    lines = text.splitlines()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            if names is None or n.name in names:
                print(f"\n--- {n.name} ---")
                print("\n".join(lines[n.lineno-1:n.end_lineno]))

def show_module_assignments(path):
    p = ROOT / path
    banner(path + " :: MODULE CONSTANTS")
    if not p.exists():
        print("MISSING")
        return
    text = p.read_text(encoding="utf-8")
    tree = ast.parse(text)
    lines = text.splitlines()
    for n in tree.body:
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            print("\n".join(lines[n.lineno-1:n.end_lineno]))

def walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from walk(v, f"{path}[{i}]")
    else:
        yield path, o

def dump_json(path, keywords=None):
    p = ROOT / path
    banner(path)
    if not p.exists():
        print("MISSING")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    if not keywords:
        print(json.dumps(d, indent=2, default=str))
        return
    for k, v in walk(d):
        low = k.lower()
        if any(x.lower() in low for x in keywords):
            print(k, "=", v)

# ------------------------------------------------------------------
# A. Exact Methodology implementation checks
# ------------------------------------------------------------------
show_defs(
    "models/bert_tav_regression.py",
    {"SequenceEncoder", "BertTAVRegression"}
)

show_module_assignments(
    "scripts/build_chsims_final_qvr.py"
)
show_defs(
    "scripts/build_chsims_final_qvr.py",
    {
        "make_variants",
        "make_effect_rows",
        "reliability_from_effects",
        "add_qvr",
        "load_base_model",
        "load_residual",
        "predict_b0_variants",
        "final_predictions",
    }
)

show_defs(
    "scripts/chsims_semantic_utils_frozen_v3.py",
    None
)

show_defs(
    "scripts/train_chsims_oof_vision_residual.py",
    {
        "SelectiveVisionResidual",
        "fit_normalizer",
        "normalize_features",
        "main",
    }
)

show_defs(
    "scripts/build_chsims_oof_base.py",
    {"make_optimizer", "main"}
)

show_defs(
    "scripts/train_chsims_b0.py",
    {"main"}
)

show_defs(
    "data/loaders/mmsa_pickle.py",
    None
)

# ------------------------------------------------------------------
# B. MOSI/MOSEI exact training + explanation paths
# ------------------------------------------------------------------
show_module_assignments(
    "scripts/train_bert_baseline.py"
)
show_defs(
    "scripts/train_bert_baseline.py",
    None
)

show_module_assignments(
    "scripts/evaluate_mosei_semantic_seed.py"
)
show_defs(
    "scripts/evaluate_mosei_semantic_seed.py",
    {
        "load_model",
        "checkpoint_path",
        "cache_path",
        "derive_thresholds",
        "analyse_split",
        "main",
    }
)

# ------------------------------------------------------------------
# C. Faithfulness/statistics exact implementation
# ------------------------------------------------------------------
show_module_assignments(
    "scripts/evaluate_chsims_deletion_faithfulness.py"
)
show_defs(
    "scripts/evaluate_chsims_deletion_faithfulness.py",
    {
        "bootstrap_mean_difference",
        "choose_top_bottom",
        "delete_span",
        "encode_text",
        "evaluate_seed",
    }
)

for f in [
    "scripts/final_review/01_chsims_paired_bootstrap.py",
    "scripts/final_review/14_raw_effect_stability.py",
    "scripts/final_review/22_deletion_controls.py",
    "scripts/final_review/24_attribution_baseline.py",
    "scripts/final_review/25_tie_aware_controls.py",
    "scripts/final_review/26_r_value_analysis.py",
    "scripts/final_review/27_r_beyond_q.py",
    "scripts/final_review/30_effective_early_stop_audit.py",
]:
    show_module_assignments(f)

# ------------------------------------------------------------------
# D. Frozen q/v/r definitions
# ------------------------------------------------------------------
dump_json(
    "outputs/chsims_semantic/qvr/qvr_summary.json",
    [
        "effect_definition",
        "tau",
        "q_definition",
        "v_definition",
        "r_definition",
        "active",
        "candidate",
        "checkpoint",
        "epoch",
        "threshold",
    ],
)

# ------------------------------------------------------------------
# E. Dataset files, exact split sizes and stored dimensions
# ------------------------------------------------------------------
banner("PROCESSED DATASET FILES / SPLITS / DIMENSIONS")
for f in sorted(glob.glob("/home/insuper/CSER_DATA/processed/*/*.pkl")):
    try:
        data = pickle.load(open(f, "rb"))
    except Exception as e:
        print(f, "LOAD ERROR", e)
        continue

    print("\nFILE:", f)

    for split, v in data.items():
        if not isinstance(v, dict) or "id" not in v:
            continue

        out = {"n": len(v["id"])}

        for key in [
            "text_bert",
            "audio",
            "vision",
            "labels",
            "label",
            "regression_labels",
            "raw_text",
        ]:
            if key in v:
                obj = v[key]
                out[key] = getattr(obj, "shape", type(obj).__name__)

        print(split, out)

        label_key = next(
            (
                k for k in
                ["labels", "label", "regression_labels"]
                if k in v
            ),
            None,
        )

        if label_key is not None:
            import numpy as np
            y = np.asarray(v[label_key]).reshape(-1)
            print(
                " label_key=", label_key,
                " min=", float(y.min()),
                " max=", float(y.max()),
                " zero_count=", int((y == 0).sum()),
            )

# ------------------------------------------------------------------
# F. Per-seed predictive metrics; this closes missing F1 std
# ------------------------------------------------------------------
banner("ALL PREDICTIVE METRIC JSONS")
for dataset in ["mosi", "mosei", "chsims"]:
    files = sorted(
        glob.glob(
            str(
                ROOT
                / f"outputs/baseline_bert/{dataset}/seed_*/metrics.json"
            )
        )
    )

    print("\nDATASET:", dataset, "FILES:", len(files))

    for f in files:
        d = json.load(open(f))
        print("\n", f)

        for k, v in walk(d):
            lk = k.lower()
            if any(
                x in lk
                for x in [
                    "mae",
                    "corr",
                    "acc2",
                    "acc_2",
                    "f1",
                    "best_epoch",
                    "training",
                ]
            ):
                if not isinstance(v, (dict, list)):
                    print(k, "=", v)

# paper_numbers is the authoritative final numerical record
dump_json(
    "outputs/final_review/paper_numbers.json",
    [
        "mosi",
        "mosei",
        "chsims",
        "f1",
        "std",
        "pending",
        "ensemble",
    ],
)

# ------------------------------------------------------------------
# G. CH-SIMS OOF/residual/protocol verification
# ------------------------------------------------------------------
for f in [
    "outputs/chsims_oof/base_seed_42/oof_summary.json",
    "outputs/final_review/b0_effective_training_protocol.json",
    "outputs/final_review/chsims_paired_bootstrap.json",
    "outputs/final_review/ensemble_fair_audit.json",
]:
    if (ROOT / f).exists():
        dump_json(
            f,
            [
                "fold",
                "seed",
                "epoch",
                "mae",
                "acc2",
                "null",
                "tolerance",
                "feature_mean",
                "feature_std",
                "gain",
                "bootstrap",
                "mcnemar",
            ],
        )

# ------------------------------------------------------------------
# H. MOSEI semantic artifacts: establish exactly what exists
# ------------------------------------------------------------------
banner("MOSEI SEMANTIC / EXPLANATION ARTIFACTS")
patterns = [
    "outputs/**/*mosei*semantic*",
    "outputs/**/*mosei*qvr*",
    "outputs/**/*mosei*relation*",
    "outputs/**/*mosei*deletion*",
]
seen = set()
for pat in patterns:
    for p in glob.glob(str(ROOT / pat), recursive=True):
        if p in seen:
            continue
        seen.add(p)
        pp = Path(p)
        if pp.is_file():
            print(pp.relative_to(ROOT), pp.stat().st_size)

# ------------------------------------------------------------------
# I. Context / relation-graph negative branches: terminology + datasets
# ------------------------------------------------------------------
banner("CONTEXT / RELATION / GRAPH DEVELOPMENT FILES")
for p in sorted(
    set(
        glob.glob(str(ROOT / "scripts/*context*.py"))
        + glob.glob(str(ROOT / "scripts/*relation*.py"))
        + glob.glob(str(ROOT / "scripts/*graph*.py"))
    )
):
    pp = Path(p)
    print("\nFILE:", pp.relative_to(ROOT))
    try:
        text = pp.read_text(encoding="utf-8")
        tree = ast.parse(text)
        lines = text.splitlines()
        for n in tree.body:
            if isinstance(n, (ast.Assign, ast.AnnAssign)):
                print("\n".join(lines[n.lineno-1:n.end_lineno]))
    except Exception as e:
        print("ERROR:", e)

# ------------------------------------------------------------------
# J. Software / hardware: read-only, no model loading
# ------------------------------------------------------------------
banner("SOFTWARE")
mods = ["torch", "transformers", "numpy", "scipy", "sklearn"]
print("python =", platform.python_version())
for name in mods:
    try:
        mod = __import__(name)
        print(name, "=", getattr(mod, "__version__", "UNKNOWN"))
    except Exception as e:
        print(name, "ERROR", e)

banner("GPU / DRIVER -- READ ONLY")
try:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    )
    print(out)
except Exception as e:
    print("nvidia-smi ERROR:", e)

# ------------------------------------------------------------------
# K. Final review manifest + pending items
# ------------------------------------------------------------------
dump_json(
    "outputs/final_review/final_review_manifest.json",
    [
        "project",
        "snapshot",
        "paper_numbers_validation",
        "file_count",
        "freeze",
        "remaining",
    ],
)

banner("AUDIT COMPLETE")
print("READ-ONLY FACT AUDIT ONLY.")
print("NO TRAINING, MODEL SELECTION, OR TEST-DRIVEN TUNING WAS PERFORMED.")
