import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "mosi": "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl",
    "mosei": "/home/insuper/CSER_DATA/processed/MOSEI/unaligned_50.pkl",
}

SOURCES = {
    "counterfactual": ROOT / "scripts/build_counterfactual_evidence_cache.py",
    "robust": ROOT / "scripts/build_robust_evidence_cache.py",
    "av": ROOT / "scripts/build_av_evidence_cache.py",
}


def paths(dataset, seed):
    d = ROOT / "data/evidence" / dataset / f"seed_{seed}"
    d.mkdir(parents=True, exist_ok=True)

    return {
        "data": DATASETS[dataset],
        "b0": str(
            ROOT
            / "outputs/baseline_bert"
            / dataset
            / f"seed_{seed}"
            / "checkpoint.pt"
        ),
        "counterfactual": str(d / "counterfactual.pt"),
        "counterfactual_audit": str(d / "counterfactual_audit.json"),
        "robust": str(d / "robust.pt"),
        "robust_audit": str(d / "robust_audit.json"),
        "av": str(d / "av.pt"),
        "av_audit": str(d / "av_audit.json"),
    }


def replace_required(source, old, new):
    if old not in source:
        raise RuntimeError(
            f"Required source token not found: {old}"
        )
    return source.replace(old, new)


def transform(stage, dataset, seed):
    source_path = SOURCES[stage]
    source = source_path.read_text(encoding="utf-8")
    p = paths(dataset, seed)

    source = replace_required(
        source,
        "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl",
        p["data"]
    )

    source = replace_required(
        source,
        "outputs/baseline_bert/mosi/seed_42/checkpoint.pt",
        p["b0"]
    )

    if stage == "counterfactual":
        source = replace_required(
            source,
            "data/evidence/mosi_counterfactual_evidence.pt",
            p["counterfactual"]
        )
        source = replace_required(
            source,
            "data/evidence/mosi_counterfactual_evidence_audit.json",
            p["counterfactual_audit"]
        )

    elif stage == "robust":
        source = replace_required(
            source,
            "data/evidence/mosi_counterfactual_evidence.pt",
            p["counterfactual"]
        )
        source = replace_required(
            source,
            "data/evidence/mosi_robust_evidence.pt",
            p["robust"]
        )
        source = replace_required(
            source,
            "data/evidence/mosi_robust_evidence_audit.json",
            p["robust_audit"]
        )

    elif stage == "av":
        source = replace_required(
            source,
            "data/evidence/mosi_av_evidence.pt",
            p["av"]
        )
        source = replace_required(
            source,
            "data/evidence/mosi_av_evidence_audit.json",
            p["av_audit"]
        )

    return source_path, source, p


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=DATASETS.keys(),
        required=True
    )

    parser.add_argument(
        "--seed",
        type=int,
        required=True
    )

    parser.add_argument(
        "--stage",
        choices=SOURCES.keys(),
        required=True
    )

    parser.add_argument(
        "--gpu",
        type=int,
        default=0
    )

    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    source_path, source, p = transform(
        args.stage,
        args.dataset,
        args.seed
    )

    print("GENERIC EVIDENCE STAGE")
    print("dataset=", args.dataset)
    print("seed=", args.seed)
    print("stage=", args.stage)
    print("physical_gpu=", args.gpu)
    print("b0=", p["b0"])

    scope = {
        "__name__": "__main__",
        "__file__": str(source_path),
        "__package__": None,
    }

    exec(
        compile(
            source,
            str(source_path),
            "exec"
        ),
        scope
    )


if __name__ == "__main__":
    main()
