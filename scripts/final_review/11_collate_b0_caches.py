import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/insuper/CSER-Net")
OUT = ROOT / "outputs/final_review/b0_collated.json"

SEARCH_ROOTS = [
    ROOT / "outputs/final_review",
    ROOT / "outputs",
]

QTY = ["q", "v", "r", "S", "C"]


def classify(obj):
    keys = set(obj.keys())
    if {"relation_rule", "relevance_threshold"} <= keys:
        return "relations"
    if {"tau", "splits", "q_definition"} <= keys:
        return "qvr"
    return None


def backbone_from_path(path):
    text = str(path)
    m = re.search(r"(?:b0|backbone)[_\-]?seed[_\-]?(\d+)", text)
    if m:
        return int(m.group(1))
    seeds = re.findall(r"seed[_\-](\d+)", text)
    stem = re.findall(r"seed[_\-](\d+)", Path(text).stem)
    rest = [s for s in seeds if s not in stem]
    if rest:
        return int(rest[0])
    if len(seeds) >= 2:
        return int(seeds[0])
    return None


def residual_from_path(path):
    m = re.search(r"seed[_\-](\d+)", Path(str(path)).stem)
    return int(m.group(1)) if m else None


def load_cache(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def node_key(sample, node):
    return (
        str(sample["id"]),
        int(node["start"]),
        int(node["end"]),
        str(node["type"]),
        str(node["surface"]),
    )


def collect_test_nodes(cache):
    rows = {}
    for sample in cache["splits"]["test"]:
        for node in sample["metadata"]:
            key = node_key(sample, node)
            q = float(node["relevance_q"])
            v = float(node["valence_v"])
            r = float(node["reliability_r"])
            rows[key] = {
                "q": q,
                "v": v,
                "r": r,
                "S": q * r,
                "C": q * r * v,
                "relation": node.get("relation"),
                "prediction": sample.get("prediction"),
            }
    return rows


def main():
    qvr_files = []
    rel_files = []
    seen = set()

    for root in SEARCH_ROOTS:
        for path in sorted(root.rglob("*.pt")):
            if path in seen:
                continue
            if "chsims" not in str(path).lower():
                continue
            seen.add(path)
            try:
                obj = load_cache(path)
            except Exception:
                continue
            kind = classify(obj)
            if kind == "qvr":
                qvr_files.append(path)
            elif kind == "relations":
                rel_files.append(path)

    qvr_entries = []
    for path in qvr_files:
        obj = load_cache(path)
        bb = backbone_from_path(path)
        rs = residual_from_path(path)
        qvr_entries.append({
            "path": str(path),
            "backbone": bb,
            "residual_seed": rs,
            "tau": float(obj["tau"]),
            "n_test_nodes": sum(
                len(s["metadata"]) for s in obj["splits"]["test"]
            ),
        })

    # group and average residual seeds per backbone
    per_backbone = {}
    for path in qvr_files:
        obj = load_cache(path)
        bb = backbone_from_path(path)
        if bb is None:
            continue
        nodes = collect_test_nodes(obj)
        bucket = per_backbone.setdefault(bb, {})
        for key, row in nodes.items():
            bucket.setdefault(key, []).append(row)

    backbones = {}
    for bb, bucket in sorted(per_backbone.items()):
        table = {}
        for key, rows in bucket.items():
            agg = {}
            for qty in QTY:
                agg[qty] = float(np.mean([r[qty] for r in rows]))
            rels = [r["relation"] for r in rows if r["relation"]]
            if rels:
                agg["relation"] = max(set(rels), key=rels.count)
            else:
                agg["relation"] = None
            agg["prediction"] = rows[0]["prediction"]
            table[key] = agg
        backbones[str(bb)] = table

    result = {
        "qvr_files": [str(p) for p in qvr_files],
        "relation_files": [str(p) for p in rel_files],
        "qvr_entries": qvr_entries,
        "n_backbones": len(backbones),
        "backbones": sorted(int(b) for b in backbones),
        "nodes": {
            bb: table for bb, table in backbones.items()
        },
    }

    OUT.write_text(json.dumps(result, indent=2))
    print("QVR files found:", len(qvr_files))
    for e in qvr_entries:
        print(" ", e["path"])
        print("    backbone=%s residual=%s tau=%.5f nodes=%d"
              % (e["backbone"], e["residual_seed"], e["tau"],
                 e["n_test_nodes"]))
    print("Backbones usable:", result["backbones"])
    print("OUTPUT:", OUT)

    if len(backbones) < 2:
        print("WARNING: fewer than 2 backbones found.")
        print("Send logs/final_review/b0_status.txt back for path fix.")
        sys.exit(2)


if __name__ == "__main__":
    main()
