import os
import gc
import ast
import sys
import math
import json
import runpy
import hashlib

from pathlib import Path

import numpy as np
import torch

from easydict import EasyDict
from transformers import AutoTokenizer

ROOT = Path.cwd()
OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))

from data.loaders.mmsa_pickle import MMSAPickleDataset
from models.bert_tav_regression import BertTAVRegression

DATA = Path.home() / "CSER_DATA/processed"

RUNNER = ROOT / "cross_arch_review_v2/train_review_verified.py"

EXPECTED_RUNNER = (
    "b24238f14e9fc64cc9d1ab72bdd56a1d4"
    "a6afd6947ddb26dea57783bbf2f5494"
)

FILES = {
    "sims": DATA / "CHSIMS/unaligned_39.pkl",
    "mosi": DATA / "MOSI/unaligned_50.pkl",
    "mosei": DATA / "MOSEI/unaligned_50.pkl"
}

SEEDS = [1, 42, 2026]
MODELS = ["b0", "self_mm", "almt"]

DEVICE = torch.device("cuda:0")
TOL = 1e-4

def sha256(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for b in iter(
            lambda: f.read(8 * 1024 * 1024), b""
        ):
            h.update(b)

    return h.hexdigest()


assert sha256(RUNNER) == EXPECTED_RUNNER
assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

torch.set_grad_enabled(False)

print("===== FROZEN MODEL REVIEW =====")

R = runpy.run_path(
    str(RUNNER),
    run_name="sear_frozen_review"
)

R["verify_repo"]()

# Reuse original A/V functions without executing
# the original cache-building script.

av_path = ROOT / "scripts/build_av_evidence_cache.py"

source = av_path.read_text()
tree = ast.parse(source)

names = [
    "make_segments",
    "neighbor_replacement",
    "make_perturbations",
    "reliability"
]

nodes = {
    n.name: n
    for n in tree.body
    if isinstance(n, ast.FunctionDef)
}

parts = [
    ast.get_source_segment(source, nodes[k])
    for k in names
]

av_source = "\n\n".join(parts)

av_hash = hashlib.sha256(
    av_source.encode()
).hexdigest()

assert av_hash == (
    "5c4aec1c2f74a1545f8e2b1a6abfb53a"
    "f7d596ad8d85d7e964b1899f60c37f7a"
), "A/V functions differ from supplied release"

env = {
    "torch": torch,
    "np": np,
    "math": math
}

exec(
    compile(av_source, str(av_path), "exec"),
    env
)

segments_fn = env["make_segments"]
perturb_fn = env["make_perturbations"]
reliability_fn = env["reliability"]

print("ORIGINAL A/V FUNCTIONS: VERIFIED")
print("A/V FUNCTION HASH:", av_hash)

R["setup_imports"]()
print("MMSA NAMESPACE SETUP: PASS")

classes = {
    name: R["load_classes"](name)[0]
    for name in ["self_mm", "almt"]
}


def load_model(name, ds, seed, dataset):

    if name == "b0":

        ds_name = "chsims" if ds == "sims" else ds

        p = (
            ROOT / "outputs/baseline_bert"
            / ds_name / f"seed_{seed}"
            / "checkpoint.pt"
        )

        cfg = R["settings_for"]("self_mm", ds)

        model = BertTAVRegression(
            bert_path=cfg["pretrained"],
            audio_dim=dataset.audio.shape[-1],
            vision_dim=dataset.vision.shape[-1],
            dropout=0.3
        )

        # Trusted existing local B0 checkpoint.
        state = torch.load(
            p,
            map_location="cpu",
            weights_only=False
        )

        model.load_state_dict(
            state["model"],
            strict=True
        )

        checkpoint_hash = sha256(p)

    else:

        folder = (
            ROOT / "outputs/cross_arch_v2"
            / name / ds / f"seed_{seed}"
        )

        m = json.loads(
            (folder / "manifest.json").read_text()
        )

        assert m["status"] == "COMPLETE"
        assert m["test_evaluated"] is False
        assert m["runner_sha256"] == EXPECTED_RUNNER

        p = folder / "best_checkpoint.pt"

        checkpoint_hash = sha256(p)

        assert checkpoint_hash == m["checkpoint_sha256"]

        cfg = dict(m["config"])
        cfg["device"] = DEVICE
        cfg["train_samples"] = m["train_samples"]

        model = R["Wrapped"](
            classes[name],
            EasyDict(cfg)
        )

        state = torch.load(
            p,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(
            state,
            strict=True
        )

    model.requires_grad_(False)
    model.to(DEVICE)
    model.eval()

    assert not model.training

    return model, checkpoint_hash


@torch.inference_mode()
def predict(
    name, model,
    text, audio, vision,
    al, vl
):

    t = text.to(DEVICE)
    a = audio.to(DEVICE)
    v = vision.to(DEVICE)

    if name == "b0":

        y = model(t.long(), a, v, al, vl)

    elif name == "self_mm":

        y = model(
            t.float(),
            (a, al),
            (v, vl)
        )["M"]

    else:

        y = model(t.float(), a, v)

    y = y.reshape(-1)

    assert y.numel() == text.shape[0]
    assert torch.isfinite(y).all().item()

    return y.double().cpu().numpy()


def repeat(x, n):
    return x.unsqueeze(0).repeat(
        n, *([1] * x.ndim)
    )


def evaluate_variants(
    name, model, item,
    modality, variants, lengths
):

    n = len(variants)

    t = repeat(item["text_bert"], n)
    a = repeat(item["audio"], n)
    v = repeat(item["vision"], n)

    al = item["audio_length"].repeat(n)
    vl = item["vision_length"].repeat(n)

    if modality == "audio":
        a = variants
        al = lengths

    elif modality == "vision":
        v = variants
        vl = lengths

    elif modality == "text":
        t = variants

    return predict(name, model, t, a, v, al, vl)


def compact_delete(x, length, start, end):

    remaining = torch.cat([
        x[:start],
        x[end:length]
    ], dim=0)

    new_length = len(remaining)

    assert new_length > 0

    deleted = torch.zeros_like(x)
    deleted[:new_length] = remaining
    deleted[length:] = x[length:]

    assert torch.equal(
        deleted[:new_length],
        remaining
    )

    assert not torch.count_nonzero(
        deleted[new_length:length]
    ).item()

    assert torch.equal(
        deleted[length:],
        x[length:]
    )

    return deleted, new_length


def av_smoke(
    name, model, item,
    modality, original
):

    x = item[modality]

    length = int(
        item[modality + "_length"].item()
    )

    assert torch.isfinite(x).all().item()

    assert 1 <= length <= len(x)

    # Prevent a deletion/padding confound.

    tail_nonzero = int(
        torch.count_nonzero(x[length:]).item()
    )

    tail_zero_effect = 0.0

    if tail_nonzero:

        zero_tail = x.clone()
        zero_tail[length:] = 0.0

        tail_y = evaluate_variants(
            name, model, item,
            modality,
            torch.stack([x, zero_tail]),
            torch.tensor(
                [length, length],
                dtype=torch.long
            )
        )

        assert abs(tail_y[0] - original) <= TOL

        tail_zero_effect = float(
            tail_y[0] - tail_y[1]
        )

        print(
            "TAIL DIAGNOSTIC:",
            name, item["id"], modality,
            "nonzero:", tail_nonzero,
            "zero_tail_effect:", tail_zero_effect
        )

    rows = []

    for idx, start, end in segments_fn(
        length, 4
    ):

        if end - start >= length:
            continue

        variants, mapping = perturb_fn(
            x, length, [(idx, start, end)]
        )

        assert len(variants) == 3
        assert mapping == [
            (idx, "zero"),
            (idx, "mean"),
            (idx, "neighbor")
        ]

        deleted, new_length = compact_delete(
            x, length, start, end
        )

        batch = torch.cat([
            x.unsqueeze(0),
            variants,
            deleted.unsqueeze(0)
        ])

        lengths = torch.tensor(
            [length] * 4 + [new_length],
            dtype=torch.long
        )

        y = evaluate_variants(
            name, model, item,
            modality, batch, lengths
        )

        assert abs(y[0] - original) <= TOL

        effects = y[0] - y[1:4]

        a = float(np.median(np.abs(effects)))
        mu = float(np.median(effects))
        r = float(reliability_fn(effects))
        deletion = float(y[0] - y[4])

        assert np.isfinite([
            a, mu, r, deletion
        ]).all()

        assert a >= 0
        assert 0 <= r <= 1

        rows.append({
            "segment": idx,
            "start": start,
            "end": end,
            "original_length": length,
            "deleted_length": new_length,
            "a": a,
            "mu": mu,
            "r": r,
            "tail_nonzero": tail_nonzero,
            "tail_zero_effect": tail_zero_effect,
            "deletion_effect": deletion
        })

    return rows


def text_smoke(
    name, model, item,
    tokenizer, original
):

    t = item["text_bert"]

    candidates = [
        i for i in range(t.shape[-1])
        if t[1, i].item() == 1
        and t[0, i].item()
        not in tokenizer.all_special_ids
    ]

    if not candidates:
        return False

    i = candidates[0]

    masked = t.clone()
    masked[0, i] = tokenizer.mask_token_id

    unknown = t.clone()
    unknown[0, i] = tokenizer.unk_token_id

    dropped = t.clone()
    dropped[0, i] = tokenizer.pad_token_id
    dropped[1, i] = 0

    variants = torch.stack([
        t, masked, unknown, dropped
    ])

    y = evaluate_variants(
        name, model, item,
        "text", variants, None
    )

    assert abs(y[0] - original) <= TOL

    return True



previous_file = ROOT / 'outputs/cross_arch_audit/validation_smoke_fixed_20261227_231130' / "verified.jsonl"

previous_records = [
    json.loads(line)
    for line in previous_file.read_text().splitlines()
    if line.strip()
]

expected_keys = {
    (model, ds, seed)
    for model in MODELS
    for ds in ["sims", "mosi"]
    for seed in SEEDS
}

actual_keys = {
    (r["model"], r["dataset"], r["seed"])
    for r in previous_records
}

assert len(previous_records) == 18
assert actual_keys == expected_keys

results = []

with (OUT / "verified.jsonl").open("x") as f:

    for record in previous_records:

        assert record["status"] == "PASS"
        assert record["split"] == "valid"
        assert len(record["samples"]) == 4

        record["verification_origin"] = (
            "previous_zero_tail_smoke"
        )

        f.write(
            json.dumps(
                record, allow_nan=False
            ) + "\n"
        )

        results.append({
            "model": record["model"],
            "dataset": record["dataset"],
            "seed": record["seed"],
            "audio_segments": sum(
                len(s["audio"])
                for s in record["samples"]
            ),
            "vision_segments": sum(
                len(s["vision"])
                for s in record["samples"]
            ),
            "text_checks": sum(
                s["text_operators_checked"]
                for s in record["samples"]
            ),
            "status": "PASS",
            "verification_origin": "reused"
        })

print("PREVIOUS SUCCESSFUL CHECKS REUSED:", len(results))


for ds, path in FILES.items():

    if ds != "mosei":
        continue

    print("\n===== LOADING VALIDATION:", ds, "=====")
    print("Dataset:", path, flush=True)

    # One dataset load per dataset, not per checkpoint.

    dataset = MMSAPickleDataset(path, "valid")

    cfg = R["settings_for"]("self_mm", ds)

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["pretrained"],
        local_files_only=True
    )

    indices = np.linspace(
        0, len(dataset) - 1,
        4, dtype=int
    ).tolist()

    print("===== FULL VALIDATION TAIL AUDIT =====")

    tail_stats = {}

    for mod in ["audio", "vision"]:

        features = getattr(dataset, mod)

        lengths = np.asarray(
            getattr(dataset, mod + "_lengths")
        ).reshape(-1)

        affected = 0
        total_nonzero = 0
        total_tail_frames = 0
        nonzero_tail_frames = 0

        for i in range(len(dataset)):

            length = int(lengths[i])
            tail = features[i, length:]

            count = int(np.count_nonzero(tail))

            affected += int(count > 0)
            total_nonzero += count
            total_tail_frames += len(tail)

            nonzero_tail_frames += int(
                np.count_nonzero(
                    np.any(tail != 0, axis=-1)
                )
            )

        tail_stats[mod] = {
            "samples": len(dataset),
            "affected_samples": affected,
            "nonzero_tail_values": total_nonzero,
            "total_tail_frames": total_tail_frames,
            "nonzero_tail_frames": nonzero_tail_frames
        }

        print(mod, json.dumps(tail_stats[mod]))

    (OUT / "mosei_validation_tail_audit.json").write_text(
        json.dumps(tail_stats, indent=2)
    )

    print("VALIDATION SAMPLES:", len(dataset))
    print("FIXED SMOKE INDICES:", indices)

    for name in MODELS:

        for seed in SEEDS:

            print(
                "\nCHECKPOINT:",
                name, ds, seed,
                flush=True
            )

            model, checkpoint_hash = load_model(
                name, ds, seed, dataset
            )

            record = {
                "model": name,
                "dataset": ds,
                "seed": seed,
                "checkpoint_sha256": checkpoint_hash,
                "split": "valid",
                "samples": []
            }

            for i in indices:

                item = dataset[i]

                y = predict(
                    name, model,
                    repeat(item["text_bert"], 2),
                    repeat(item["audio"], 2),
                    repeat(item["vision"], 2),
                    item["audio_length"].repeat(2),
                    item["vision_length"].repeat(2)
                )

                assert abs(y[0] - y[1]) <= TOL

                original = float(y[0])

                audio = av_smoke(
                    name, model, item,
                    "audio", original
                )

                vision = av_smoke(
                    name, model, item,
                    "vision", original
                )

                text = text_smoke(
                    name, model, item,
                    tokenizer, original
                )

                record["samples"].append({
                    "id": item["id"],
                    "prediction": original,
                    "audio": audio,
                    "vision": vision,
                    "text_operators_checked": text
                })

            audio_count = sum(
                len(s["audio"])
                for s in record["samples"]
            )

            vision_count = sum(
                len(s["vision"])
                for s in record["samples"]
            )

            text_count = sum(
                s["text_operators_checked"]
                for s in record["samples"]
            )

            assert audio_count > 0
            assert vision_count > 0
            assert text_count > 0

            record["status"] = "PASS"

            with (OUT / "verified.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        record,
                        allow_nan=False
                    ) + "\n"
                )

            results.append({
                "model": name,
                "dataset": ds,
                "seed": seed,
                "audio_segments": audio_count,
                "vision_segments": vision_count,
                "text_checks": text_count,
                "status": "PASS"
            })

            print(
                "PASS:",
                name, ds, seed,
                "A:", audio_count,
                "V:", vision_count,
                "T:", text_count
            )

            print(
                "VERIFIED:",
                len(results), "/27"
            )

            del model
            gc.collect()
            torch.cuda.empty_cache()

    del dataset, tokenizer

    gc.collect()


assert len(results) == 27

summary = {
    "status": "COMPLETE",
    "verified_checkpoints": len(results),
    "reused_checks": 18,
    "new_checks": 9,
    "deletion_policy": "preserve_original_tail_zero_vacated_prefix",
    "protocol_frozen": False,
    "split": "valid",
    "av_function_sha256": av_hash,
    "training_performed": False,
    "test_evaluated": False,
    "results": results
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n===== FINAL VERIFICATION SUMMARY =====")

for row in results:
    print(json.dumps(row))

print("\nALL 27 FROZEN CHECKPOINTS: PASS")
print("ORIGINAL SEAR A/V OPERATORS: PASS")
print("INDEPENDENT A/V DELETION: PASS")
print("NO TRAINING")
print("NO TEST EVALUATION")
print("NO CHECKPOINT MODIFICATION")
print("SAVED:", OUT)

