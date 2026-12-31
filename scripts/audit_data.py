#!/usr/bin/env python3

import gc
import hashlib
import importlib.util
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


DATA_ROOT = Path("/home/insuper/CSER_DATA")
PROJECT_ROOT = Path("/home/insuper/CSER-Net")

EXPECTED = {
    "MOSI": {
        "unaligned": DATA_ROOT / "processed/MOSI/unaligned_50.pkl",
        "aligned": DATA_ROOT / "processed/MOSI/aligned_50.pkl",
        "counts": {"train": 1284, "valid": 229, "test": 686},
        "total": 2199,
        "label_range": (-3.0, 3.0),
        "sha256": {
            "unaligned":
                "78e0f8b5ef8ff71558e7307848fc1fa929ecb078203f565ab22b9daab2e02524",
            "aligned":
                "d3994fd25681f9c7ad6e9c6596a6fe9b4beb85ff7d478ba978b124139002e5f9",
        },
    },
    "MOSEI": {
        "unaligned": DATA_ROOT / "processed/MOSEI/unaligned_50.pkl",
        "aligned": DATA_ROOT / "processed/MOSEI/aligned_50.pkl",
        "counts": {"train": 16326, "valid": 1871, "test": 4659},
        "total": 22856,
        "label_range": (-3.0, 3.0),
        "sha256": {
            "unaligned":
                "ad8b23d50557045e7d47959ce6c5b955d8d983f2979c7d9b7b9226f6dd6fec1f",
            "aligned":
                "45eccfb748a87c80ecab9bfac29582e7b1466bf6605ff29d3b338a75120bf791",
        },
    },
    "CHSIMS": {
        "unaligned": DATA_ROOT / "processed/CHSIMS/unaligned_39.pkl",
        "aligned": None,
        "counts": {"train": 1368, "valid": 456, "test": 457},
        "total": 2281,
        "label_range": (-1.0, 1.0),
        "sha256": {
            "unaligned":
                "c9e20c13ec0454d98bb9c1e520e490c75146bfa2dfeeea78d84de047dbdd442f",
        },
    },
}

COMMON_REQUIRED_KEYS = {
    "raw_text",
    "audio",
    "vision",
    "id",
    "text",
    "text_bert",
    "regression_labels",
}


def sha256_file(path: Path, chunk_size=1024 * 1024 * 16):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_id(sample_id):
    """
    Expected:
      MOSI/MOSEI: video_id$_$clip_number
      CH-SIMS:     video_XXXX$_$clip_number
    """
    s = str(sample_id)

    if "$_$" not in s:
        return None, None

    video_id, clip = s.rsplit("$_$", 1)

    try:
        clip_index = int(clip)
    except ValueError:
        return video_id, None

    return video_id, clip_index


def finite_stats(array, chunk_size=256):
    """
    Chunked scan to avoid creating giant temporary boolean arrays.
    """
    a = np.asarray(array)

    if a.dtype.kind not in "biufc":
        return {
            "nan": None,
            "inf": None,
            "finite": None,
        }

    nan_count = 0
    inf_count = 0

    if a.ndim == 0:
        chunks = [a]
    else:
        chunks = (
            a[i:i + chunk_size]
            for i in range(0, len(a), chunk_size)
        )

    for chunk in chunks:
        chunk = np.asarray(chunk)
        nan_count += int(np.isnan(chunk).sum())
        inf_count += int(np.isinf(chunk).sum())

    return {
        "nan": nan_count,
        "inf": inf_count,
        "finite": nan_count == 0 and inf_count == 0,
    }


def exact_array_equal(a, b):
    a = np.asarray(a)
    b = np.asarray(b)

    if a.shape != b.shape:
        return False

    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        return bool(np.allclose(a, b, equal_nan=True, rtol=0, atol=0))

    return bool(np.array_equal(a, b))


def analyze_context(ids):
    groups = defaultdict(list)
    parse_failures = []

    for row_idx, sid in enumerate(ids):
        video_id, clip_idx = parse_id(sid)

        if video_id is None or clip_idx is None:
            parse_failures.append(str(sid))
            continue

        groups[video_id].append((clip_idx, row_idx, str(sid)))

    samples_with_previous = 0
    samples_without_previous = 0
    row_order_inversions = 0
    duplicate_clip_positions = 0

    for video_id, items in groups.items():

        sorted_items = sorted(items, key=lambda x: (x[0], x[1]))

        clip_indices = [x[0] for x in sorted_items]

        if len(set(clip_indices)) != len(clip_indices):
            duplicate_clip_positions += len(clip_indices) - len(set(clip_indices))

        for j in range(len(sorted_items)):
            if j == 0:
                samples_without_previous += 1
            else:
                samples_with_previous += 1

        original = sorted(items, key=lambda x: x[1])
        original_clips = [x[0] for x in original]

        for a, b in zip(original_clips[:-1], original_clips[1:]):
            if b < a:
                row_order_inversions += 1

    total_valid = samples_with_previous + samples_without_previous

    return {
        "videos": len(groups),
        "parse_failures": len(parse_failures),
        "parse_failure_examples": parse_failures[:10],
        "samples_with_previous_context": samples_with_previous,
        "samples_without_previous_context": samples_without_previous,
        "previous_context_fraction":
            (samples_with_previous / total_valid) if total_valid else 0.0,
        "row_order_inversions": row_order_inversions,
        "duplicate_clip_positions": duplicate_clip_positions,
    }


def check_split(dataset_name, split_name, d, expected_count, label_range):
    result = {
        "split": split_name,
        "expected_count": expected_count,
        "errors": [],
        "warnings": [],
    }

    if not isinstance(d, dict):
        result["errors"].append("Split object is not a dictionary.")
        return result

    keys = set(d.keys())
    missing = sorted(COMMON_REQUIRED_KEYS - keys)

    result["keys"] = sorted(keys)
    result["missing_required_keys"] = missing

    if missing:
        result["errors"].append(
            f"Missing required keys: {missing}"
        )

    if "id" not in d:
        return result

    ids = [str(x) for x in d["id"]]
    n = len(ids)

    result["count"] = n
    result["count_match"] = n == expected_count

    if n != expected_count:
        result["errors"].append(
            f"Count mismatch: expected {expected_count}, got {n}"
        )

    # Check first dimension / length consistency.
    field_lengths = {}

    for key, value in d.items():
        try:
            field_lengths[key] = len(value)
        except Exception:
            continue

    result["field_lengths"] = field_lengths

    inconsistent = {
        k: v
        for k, v in field_lengths.items()
        if v != n
    }

    result["inconsistent_field_lengths"] = inconsistent

    if inconsistent:
        result["errors"].append(
            f"Fields with length inconsistent with IDs: {inconsistent}"
        )

    # Duplicate IDs.
    duplicate_count = n - len(set(ids))
    result["duplicate_id_count"] = duplicate_count

    if duplicate_count:
        result["errors"].append(
            f"{duplicate_count} duplicate sample IDs found."
        )

    # ID parsing / context.
    result["context"] = analyze_context(ids)

    if result["context"]["parse_failures"] > 0:
        result["errors"].append(
            f'{result["context"]["parse_failures"]} IDs could not be parsed.'
        )

    if result["context"]["duplicate_clip_positions"] > 0:
        result["warnings"].append(
            "Duplicate clip positions exist within video groups."
        )

    # Labels.
    labels = np.asarray(d["regression_labels"]).reshape(-1)

    result["label_shape"] = list(np.asarray(d["regression_labels"]).shape)
    result["label_min"] = float(np.nanmin(labels))
    result["label_max"] = float(np.nanmax(labels))
    result["label_mean"] = float(np.nanmean(labels))
    result["label_nan"] = int(np.isnan(labels).sum())
    result["label_inf"] = int(np.isinf(labels).sum())

    lo, hi = label_range

    outside = int(
        np.sum((labels < lo - 1e-7) | (labels > hi + 1e-7))
    )

    result["labels_outside_expected_range"] = outside

    if result["label_nan"] or result["label_inf"]:
        result["errors"].append(
            "Non-finite sentiment labels detected."
        )

    if outside:
        result["errors"].append(
            f"{outside} labels outside expected range [{lo}, {hi}]."
        )

    # Main modality shape and finite checks.
    modality_info = {}

    for key in ["text", "audio", "vision", "text_bert"]:
        if key not in d:
            continue

        arr = np.asarray(d[key])

        modality_info[key] = {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }

        if key in {"text", "audio", "vision"}:
            fs = finite_stats(arr)
            modality_info[key].update(fs)

            if fs["finite"] is False:
                result["errors"].append(
                    f"{key} contains NaN/Inf values."
                )

    result["modalities"] = modality_info

    # Unaligned sequence lengths.
    for modality, length_key in [
        ("audio", "audio_lengths"),
        ("vision", "vision_lengths"),
    ]:
        if modality in d and length_key in d:
            max_len = np.asarray(d[modality]).shape[1]
            lengths = np.asarray(d[length_key])

            bad_negative = int(np.sum(lengths < 0))
            bad_large = int(np.sum(lengths > max_len))
            zero_count = int(np.sum(lengths == 0))

            result[f"{length_key}_stats"] = {
                "min": int(np.min(lengths)),
                "max": int(np.max(lengths)),
                "zero_count": zero_count,
                "negative_count": bad_negative,
                "greater_than_tensor_length": bad_large,
                "tensor_max_length": int(max_len),
            }

            if bad_negative or bad_large:
                result["errors"].append(
                    f"Invalid values in {length_key}."
                )

            if zero_count:
                result["warnings"].append(
                    f"{zero_count} samples have zero {modality} length."
                )

    return result


def check_overlap(split_ids):
    train = set(split_ids["train"])
    valid = set(split_ids["valid"])
    test = set(split_ids["test"])

    return {
        "train_valid": sorted(train & valid),
        "train_test": sorted(train & test),
        "valid_test": sorted(valid & test),
    }


def official_fold_check(dataset_name, split_ids):
    if dataset_name == "MOSI":
        fold_file = (
            DATA_ROOT
            / "authoritative/CMU-MultimodalSDK"
            / "mmsdk/mmdatasdk/dataset/standard_datasets"
            / "CMU_MOSI/cmu_mosi_std_folds.py"
        )
    elif dataset_name == "MOSEI":
        fold_file = (
            DATA_ROOT
            / "authoritative/CMU-MultimodalSDK"
            / "mmsdk/mmdatasdk/dataset/standard_datasets"
            / "CMU_MOSEI/cmu_mosei_std_folds.py"
        )
    else:
        return {
            "available": False,
            "reason": "No CMU fold file used for CH-SIMS."
        }

    if not fold_file.exists():
        return {
            "available": False,
            "reason": f"Fold file missing: {fold_file}",
        }

    module = load_module(
        fold_file,
        f"{dataset_name.lower()}_folds"
    )

    official = {
        "train": set(module.standard_train_fold),
        "valid": set(module.standard_valid_fold),
        "test": set(module.standard_test_fold),
    }

    output = {
        "available": True,
        "official_video_counts": {
            k: len(v) for k, v in official.items()
        },
        "violations": {},
    }

    for split_name, ids in split_ids.items():
        wrong = []

        for sid in ids:
            video_id, clip_idx = parse_id(sid)

            if video_id not in official[split_name]:
                wrong.append(sid)

        output["violations"][split_name] = {
            "count": len(wrong),
            "examples": wrong[:20],
        }

    return output


def compare_aligned_unaligned(unaligned, aligned):
    result = {}

    for split in ["train", "valid", "test"]:
        u = unaligned[split]
        a = aligned[split]

        result[split] = {
            "ids_identical":
                [str(x) for x in u["id"]] ==
                [str(x) for x in a["id"]],

            "labels_identical":
                exact_array_equal(
                    u["regression_labels"],
                    a["regression_labels"]
                ),

            "raw_text_identical":
                list(map(str, u["raw_text"])) ==
                list(map(str, a["raw_text"])),
        }

    return result


def save_split_ids(dataset_name, split_ids):
    out_dir = DATA_ROOT / "splits" / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    for split, ids in split_ids.items():
        path = out_dir / f"{split}_ids.txt"
        with path.open("w", encoding="utf-8") as f:
            for sid in ids:
                f.write(str(sid) + "\n")


def repository_commit(repo_path):
    head_file = repo_path / ".git/HEAD"

    # Use subprocess only here because repository provenance matters.
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return None


def audit_dataset(dataset_name):
    cfg = EXPECTED[dataset_name]

    print("\n" + "=" * 90)
    print(f"AUDITING {dataset_name}")
    print("=" * 90)

    ds_report = {
        "dataset": dataset_name,
        "errors": [],
        "warnings": [],
        "expected_counts": cfg["counts"],
        "expected_total": cfg["total"],
        "label_range": list(cfg["label_range"]),
        "files": {},
    }

    # File existence + SHA.
    for version in ["unaligned", "aligned"]:
        path = cfg.get(version)

        if path is None:
            continue

        if not path.exists():
            ds_report["errors"].append(
                f"Missing file: {path}"
            )
            continue

        print(f"\nHashing {path.name} ...")
        actual_hash = sha256_file(path)
        expected_hash = cfg["sha256"][version]

        hash_ok = actual_hash.lower() == expected_hash.lower()

        ds_report["files"][version] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": actual_hash,
            "expected_sha256": expected_hash,
            "hash_match": hash_ok,
        }

        print(
            f"  SHA256: {'PASS' if hash_ok else 'FAIL'}"
        )

        if not hash_ok:
            ds_report["errors"].append(
                f"{version} SHA-256 mismatch."
            )

    unaligned_path = cfg["unaligned"]

    if not unaligned_path.exists():
        return ds_report

    print("\nLoading unaligned pickle ...")
    unaligned = load_pickle(unaligned_path)

    if set(unaligned.keys()) != {"train", "valid", "test"}:
        ds_report["errors"].append(
            f"Unexpected top-level keys: {list(unaligned.keys())}"
        )

    split_ids = {}

    ds_report["splits"] = {}

    for split in ["train", "valid", "test"]:
        print(f"Checking {dataset_name} / {split} ...")

        split_report = check_split(
            dataset_name,
            split,
            unaligned[split],
            cfg["counts"][split],
            cfg["label_range"],
        )

        ds_report["splits"][split] = split_report
        ds_report["errors"].extend(
            [f"{split}: {x}" for x in split_report["errors"]]
        )
        ds_report["warnings"].extend(
            [f"{split}: {x}" for x in split_report["warnings"]]
        )

        split_ids[split] = [
            str(x) for x in unaligned[split]["id"]
        ]

    actual_total = sum(len(v) for v in split_ids.values())

    ds_report["actual_total"] = actual_total
    ds_report["total_match"] = actual_total == cfg["total"]

    if actual_total != cfg["total"]:
        ds_report["errors"].append(
            f"Total count mismatch: expected {cfg['total']}, got {actual_total}"
        )

    # Split overlap.
    overlap = check_overlap(split_ids)
    ds_report["split_overlap"] = {
        k: {
            "count": len(v),
            "examples": v[:20]
        }
        for k, v in overlap.items()
    }

    if any(overlap.values()):
        ds_report["errors"].append(
            "Sample ID leakage detected between splits."
        )

    # Official CMU video fold check.
    fold_result = official_fold_check(dataset_name, split_ids)
    ds_report["official_fold_check"] = fold_result

    if fold_result.get("available"):
        for split in ["train", "valid", "test"]:
            count = fold_result["violations"][split]["count"]

            if count:
                # Documented compatibility exception:
                # The verified THUIAR/MMSA MOSEI release contains four
                # training segments from video -NFrJFQijFE. This video is
                # not listed in the current CMU SDK standard folds, but the
                # segments occur only in MMSA train and never in valid/test.
                # Retain them to preserve the verified MMSA benchmark
                # protocol (16326/1871/4659) and record the discrepancy.
                bad_ids = fold_result["violations"][split]["examples"]
                bad_videos = sorted({
                    parse_id(x)[0] for x in bad_ids
                })

                known_mmsa_exception = (
                    dataset_name == "MOSEI"
                    and split == "train"
                    and count == 4
                    and bad_videos == ["-NFrJFQijFE"]
                )

                if known_mmsa_exception:
                    ds_report["warnings"].append(
                        "Documented MOSEI protocol exception: "
                        "4 training samples from video -NFrJFQijFE are "
                        "present in the verified THUIAR/MMSA release but "
                        "the video is absent from the current CMU SDK fold "
                        "lists. Samples retained; no valid/test occurrence."
                    )
                else:
                    ds_report["errors"].append(
                        f"{split}: {count} samples violate official CMU video fold."
                    )

    # Save frozen split IDs.
    save_split_ids(dataset_name, split_ids)

    # Aligned/unaligned identity.
    aligned_path = cfg.get("aligned")

    if aligned_path is not None and aligned_path.exists():
        print("Loading aligned pickle for reconciliation ...")
        aligned = load_pickle(aligned_path)

        comparison = compare_aligned_unaligned(
            unaligned,
            aligned,
        )

        ds_report["aligned_vs_unaligned"] = comparison

        for split, values in comparison.items():
            for check_name, ok in values.items():
                if not ok:
                    ds_report["errors"].append(
                        f"{split}: aligned/unaligned {check_name} failed."
                    )

        del aligned
        gc.collect()

    del unaligned
    gc.collect()

    return ds_report


def main():
    print("=" * 90)
    print("CSER-NET DATA PROTOCOL AUDIT")
    print("=" * 90)

    report = {
        "project": "CSER-Net",
        "data_root": str(DATA_ROOT),
        "source_commits": {
            "CMU-MultimodalSDK": repository_commit(
                DATA_ROOT / "authoritative/CMU-MultimodalSDK"
            ),
            "THUIAR-MMSA": repository_commit(
                DATA_ROOT / "authoritative/MMSA"
            ),
        },
        "datasets": {},
    }

    global_errors = []
    global_warnings = []

    for dataset_name in ["MOSI", "MOSEI", "CHSIMS"]:
        ds_report = audit_dataset(dataset_name)

        report["datasets"][dataset_name] = ds_report

        global_errors.extend(
            [f"{dataset_name}: {x}" for x in ds_report["errors"]]
        )

        global_warnings.extend(
            [f"{dataset_name}: {x}" for x in ds_report["warnings"]]
        )

    report["errors"] = global_errors
    report["warnings"] = global_warnings
    report["passed"] = len(global_errors) == 0

    audit_dir = PROJECT_ROOT / "data/audits"
    audit_dir.mkdir(parents=True, exist_ok=True)

    report_path = audit_dir / "dataset_audit.json"

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    manifest_path = DATA_ROOT / "manifests/dataset_protocol.json"

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 90)
    print("FINAL DATA AUDIT SUMMARY")
    print("=" * 90)

    for name, ds in report["datasets"].items():
        status = "PASS" if not ds["errors"] else "FAIL"

        print(
            f"{name:8s} : {status} | "
            f"total={ds.get('actual_total', 'N/A')} | "
            f"errors={len(ds['errors'])} | "
            f"warnings={len(ds['warnings'])}"
        )

        for split in ["train", "valid", "test"]:
            s = ds.get("splits", {}).get(split)

            if not s:
                continue

            c = s["context"]

            print(
                f"  {split:5s}: "
                f"n={s['count']}, "
                f"videos={c['videos']}, "
                f"prior_context={c['samples_with_previous_context']}, "
                f"row_order_inversions={c['row_order_inversions']}"
            )

    print()

    if global_warnings:
        print("WARNINGS:")
        for w in global_warnings:
            print(" -", w)
        print()

    if global_errors:
        print("ERRORS:")
        for e in global_errors:
            print(" -", e)

        print("\nDATA PROTOCOL: FAILED")
        print(f"Full report: {report_path}")
        sys.exit(1)

    print("DATA PROTOCOL: PASSED")
    print(f"Full report: {report_path}")
    print(f"Permanent manifest: {manifest_path}")


if __name__ == "__main__":
    main()
