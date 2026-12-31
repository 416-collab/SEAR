import sys
import csv
import gc
import json
import re
import runpy
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))

from scripts import evaluate_mosei_semantic_seed as M
from scripts import build_chsims_final_qvr as C

OUT = Path(__file__).resolve().parent
BASE = Path("outputs/final_review")

CH = BASE / "chsims_unbiased_20261224_172945"
IG = BASE / "mosei_ig_20261225_194633"
PACK = BASE / "mosei_pack_20261225_200540"

CH_INTER = BASE / "chsims_interactions_20261224_174449"

CH_SEEDS = [1, 42, 2026]
MO_SEEDS = [1, 12, 42, 111, 2026]

TOL = 1e-5
BATCH = 32

device = torch.device("cuda:0")
assert torch.cuda.is_available()

ref = runpy.run_path(
    "scripts/final_review/31_final_predictor_ig.py"
)

concordance = ref["concordance"]
top1 = ref["top1_hit"]

def save(name, value):
    p = OUT / name
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(
        value, indent=2, allow_nan=False
    ))
    tmp.replace(p)

def resolve(path):
    p = Path(path)
    if not p.exists():
        p = Path.home() / p
    assert p.exists(), p
    return str(p.resolve())

def load(path):
    return torch.load(
        path, map_location="cpu",
        weights_only=False
    )

def stats(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    assert len(x)
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if len(x)>1 else 0.0
    }

def groups(path):
    result = defaultdict(list)
    with Path(path).open() as f:
        for row in csv.DictReader(f):
            result[str(row["id"])].append(row)
    return result

def freeze(model):
    model.eval()
    model.requires_grad_(False)
    assert not any(
        p.requires_grad for p in model.parameters()
    )
    return model

def match_nodes(sample, rows):
    lookup = {}

    for i, n in enumerate(sample["metadata"]):
        key = (int(n["start"]), int(n["end"]))
        assert key not in lookup
        lookup[key] = (i, n)

    matched = []

    for row in rows:
        key = (int(row["start"]), int(row["end"]))
        assert key in lookup

        idx, node = lookup[key]

        a = float(node["robust_absolute_effect"])
        mu = float(node["robust_effect"])

        if "a" in row:
            assert np.isclose(
                a, float(row["a"]), atol=1e-6
            )

        assert np.isclose(
            mu, float(row["mu"]), atol=1e-6
        )

        matched.append({
            "cache_index": idx,
            "start": key[0],
            "end": key[1],
            "tokens": list(map(
                int, node["token_indices"]
            )),
            "a": a,
            "mu": mu,
            "deletion": float(row["deletion_effect"])
        })

    return matched

@torch.inference_mode()
def predict(model, item, variants,
            text_only=False, clip=False, batch=BATCH):

    audio = item["audio"]
    vision = item["vision"]

    if text_only:
        audio = torch.zeros_like(audio)
        vision = torch.zeros_like(vision)

    result = []

    for chunk in variants.split(batch):
        k = len(chunk)

        p = model(
            chunk.long().to(device),
            audio.unsqueeze(0).repeat(k,1,1).to(device),
            vision.unsqueeze(0).repeat(k,1,1).to(device),
            item["audio_length"].reshape(1).repeat(k).to(device),
            item["vision_length"].reshape(1).repeat(k).to(device)
        )

        if clip:
            p = p.clamp(-1, 1)

        result.extend(p.reshape(-1).cpu().tolist())

    result = np.asarray(result, dtype=float)
    assert np.isfinite(result).all()

    return result

def variants_for(item, nodes, tok, dataset):

    original = item["text_bert"].long()

    result = [original.clone()]

    for node in nodes:

        idx = node["tokens"]

        assert idx
        assert all(
            0 <= t < original.shape[-1]
            and int(original[1,t]) == 1
            for t in idx
        )

        masked = original.clone()
        unknown = original.clone()
        dropped = original.clone()

        masked[0,idx] = tok.mask_token_id
        unknown[0,idx] = tok.unk_token_id

        dropped[1,idx] = 0

        if dataset == "mosei":
            dropped[0,idx] = tok.pad_token_id

        result.extend([
            masked, unknown, dropped
        ])

    return torch.stack(result)

def text_scores(model, item, nodes, tok, dataset):

    p = predict(
        model, item,
        variants_for(item, nodes, tok, dataset),
        text_only=True,
        clip=(dataset == "chsims")
    )

    effects = (p[0]-p[1:]).reshape(-1,3)

    return {
        "prediction": float(p[0]),
        "effects": effects.tolist(),
        "a_text": np.median(
            abs(effects), axis=1
        ).tolist()
    }

def compare(records):

    metrics = defaultdict(list)

    for rec in records:

        a = np.asarray(rec["a_full"])
        t = np.asarray(rec["a_text"])
        d = abs(np.asarray(rec["deletion_full"]))

        metrics["rank_agreement_text_full"].append(
            concordance(t,a)
        )

        metrics["top1_agreement_text_full"].append(
            top1(t,a)
        )

        metrics["full_vs_full_deletion"].append(
            concordance(a,d)
        )

        metrics["text_vs_full_deletion"].append(
            concordance(t,d)
        )

        metrics["mean_abs_attribution_change"].append(
            float(np.mean(abs(a-t)))
        )

    return {
        k: stats(v) for k,v in metrics.items()
    }

# Resolve original data and checkpoint loaders.

C.DATA_PATH = resolve(C.DATA_PATH)
C.BERT_PATH = resolve(C.BERT_PATH)

M.DATA_PATH = resolve(M.DATA_PATH)
M.BERT_PATH = resolve(M.BERT_PATH)

all_results = {
    "training": False,
    "text_only": {},
    "physical_interactions": {}
}

print("===== CH-SIMS TEXT-ONLY ATTRIBUTION =====")

data = C.MMSAPickleDataset(C.DATA_PATH, "test")
tok = C.AutoTokenizer.from_pretrained(
    C.BERT_PATH, local_files_only=True
)

model, checkpoint = C.load_base_model(data, device)
freeze(model)
del checkpoint

ix = {str(s):i for i,s in enumerate(data.ids)}

# CH-SIMS uses a shared B0.
# Text-only scores are computed once and reused.

shared = {}

for seed in CH_SEEDS:

    cache = load(
        f"outputs/chsims_semantic/qvr/seed_{seed}.pt"
    )

    samples = {
        str(s["id"]):s
        for s in cache["splits"]["test"]
    }

    rows = groups(CH / f"nodes_seed_{seed}.csv")
    assert len(rows) == 221

    results = []

    for sid, rs in rows.items():

        nodes = match_nodes(samples[sid], rs)

        signature = [
            (n["start"],n["end"],n["tokens"])
            for n in nodes
        ]

        if sid not in shared:

            score = text_scores(
                model,data[ix[sid]],
                nodes,tok,"chsims"
            )

            shared[sid] = (signature, score)

        else:
            assert shared[sid][0] == signature

        score = shared[sid][1]

        results.append({
            "id": sid,
            "nodes": nodes,
            "a_full": [n["a"] for n in nodes],
            "a_text": score["a_text"],
            "text_effects": score["effects"],
            "text_prediction": score["prediction"],
            "deletion_full": [
                n["deletion"] for n in nodes
            ]
        })

    result = compare(results)

    save(
        f"chsims_text_only_seed_{seed}.json",
        results
    )

    all_results["text_only"][
        f"chsims_{seed}"
    ] = result

    print(seed,json.dumps(result),flush=True)

    del cache,samples,rows,results
    gc.collect()

# Preserve existing CH-SIMS physical
# interaction evidence rather than recomputing it.

all_results["physical_interactions"]["chsims_existing"] = (
    json.loads(
        (CH_INTER / "interaction_summary.json").read_text()
    )
)

print("[OK] Existing CH-SIMS interaction summary reused")
print("[OK] Shared text-only scores:",len(shared))

del model,data,shared
gc.collect()
torch.cuda.empty_cache()

print("\n===== MOSEI TEXT-ONLY AND JOINT DELETION =====")

data = M.MMSAPickleDataset(M.DATA_PATH,"test")

assert len(data) == 4659

tok = M.AutoTokenizer.from_pretrained(
    M.BERT_PATH,local_files_only=True
)

ix = {str(s):i for i,s in enumerate(data.ids)}

cohort = json.loads(
    (PACK / "coalition_cohort.json").read_text()
)

joint_ids = set(cohort["ids"])
assert len(joint_ids) == 3588

def joint_delete(text,n1,n2):

    spans = sorted([
        (n1["start"],n1["end"]),
        (n2["start"],n2["end"])
    ])

    (s1,e1),(s2,e2) = spans

    assert (
        0 <= s1 < e1 <= len(text)
        and 0 <= s2 < e2 <= len(text)
    )

    if e1 > s2:
        return None

    modified = (
        text[:s1] + " "
        + text[e1:s2] + " "
        + text[e2:]
    )

    return re.sub(r"\s+"," ",modified).strip()

for seed in MO_SEEDS:

    print("\n===== MOSEI SEED",seed,"=====",
          flush=True)

    model = freeze(
        M.load_model(data,seed,device)
    )

    cache = load(M.cache_path(seed))

    samples = {
        str(s["id"]):s
        for s in cache["splits"]["test"]
    }

    rows = groups(
        IG / f"nodes_seed_{seed}.csv"
    )

    assert len(rows) == 4483

    ids = [
        sid for sid,rs in rows.items()
        if len(rs) >= 2
    ]

    assert len(ids) == 3922

    text_records = []
    interaction_records = []

    skipped_overlap = 0
    checked_singles = 0
    max_error = 0.0

    text_path = OUT / f"mosei_text_only_seed_{seed}.jsonl"
    joint_path = OUT / f"mosei_joint_deletion_seed_{seed}.jsonl"

    with text_path.open("x") as ft, \
         joint_path.open("x") as fj:

        for pos,sid in enumerate(ids,1):

            item = data[ix[sid]]

            nodes = match_nodes(
                samples[sid],rows[sid]
            )

            score = text_scores(
                model,item,nodes,tok,"mosei"
            )

            rec = {
                "id":sid,
                "nodes":nodes,
                "a_full":[n["a"] for n in nodes],
                "a_text":score["a_text"],
                "text_effects":score["effects"],
                "text_prediction":score["prediction"],
                "deletion_full":[
                    n["deletion"] for n in nodes
                ]
            }

            text_records.append(rec)

            ft.write(json.dumps(
                rec,allow_nan=False
            )+"\n")
            ft.flush()

            if sid in joint_ids:

                order = np.argsort(
                    -np.asarray(rec["a_full"]),
                    kind="stable"
                )

                i,j = map(int,order[:2])
                n1,n2 = nodes[i],nodes[j]

                text = M.clean_text(
                    data.raw_text[ix[sid]]
                )

                modified = joint_delete(text,n1,n2)

                if modified is None:

                    skipped_overlap += 1

                else:

                    stored = item["text_bert"].long()

                    max_len = stored.shape[-1]

                    joint = M.tokenize_text(
                        tok,modified,max_len
                    )

                    variants = [stored,joint]

                    # Fixed first ten eligible samples
                    # verify cached singleton effects.

                    spotcheck = checked_singles < 10

                    if spotcheck:

                        for node in [n1,n2]:

                            deleted = M.delete_span(
                                text,node["start"],node["end"]
                            )

                            variants.append(
                                M.tokenize_text(
                                    tok,deleted,max_len
                                )
                            )

                    variants = torch.stack(variants)

                    base = float(
                        samples[sid]["metadata"][0][
                            "base_prediction"
                        ]
                    )

                    def reproduction_error(p):

                        errors = [abs(p[0]-base)]

                        if spotcheck:
                            errors.extend([
                                abs(
                                    p[0]-p[2]-n1["deletion"]
                                ),
                                abs(
                                    p[0]-p[3]-n2["deletion"]
                                )
                            ])

                        return max(errors)

                    p = predict(
                        model,item,variants
                    )

                    err = reproduction_error(p)

                    if err > TOL:

                        p = predict(
                            model,item,variants,batch=1
                        )

                        err = reproduction_error(p)

                    assert err <= TOL, (
                        seed,sid,err
                    )

                    max_error = max(max_error,err)

                    if spotcheck:
                        checked_singles += 1

                    joint_effect = float(base-p[1])

                    additive = (
                        n1["deletion"]+n2["deletion"]
                    )

                    jr = {
                        "id":sid,
                        "top1_span":[
                            n1["start"],n1["end"]
                        ],
                        "top2_span":[
                            n2["start"],n2["end"]
                        ],
                        "single_1":n1["deletion"],
                        "single_2":n2["deletion"],
                        "joint_deletion":joint_effect,
                        "additive":additive,
                        "interaction":joint_effect-additive
                    }

                    interaction_records.append(jr)

                    fj.write(json.dumps(
                        jr,allow_nan=False
                    )+"\n")
                    fj.flush()

            if pos%200 == 0 or pos==len(ids):

                print(
                    seed,pos,"/",len(ids),
                    "| joint:",len(interaction_records),
                    "| error:",max_error,
                    flush=True
                )

    assert len(text_records)==3922

    assert (
        len(interaction_records)+skipped_overlap
        ==3588
    )

    x = np.asarray([
        r["interaction"]
        for r in interaction_records
    ])

    text_result = compare(text_records)

    joint_result = {
        "samples":len(x),
        "excluded_overlapping_character_spans":skipped_overlap,
        "coverage_of_ranking_cohort":len(x)/3922,
        "signed_interaction":stats(x),
        "absolute_nonadditivity":stats(abs(x)),
        "fraction_abs_ge_001":float(
            np.mean(abs(x)>=0.01)
        ),
        "fraction_abs_ge_005":float(
            np.mean(abs(x)>=0.05)
        ),
        "singleton_spotchecks":checked_singles,
        "max_reproduction_error":float(max_error)
    }

    all_results["text_only"][
        f"mosei_{seed}"
    ] = text_result

    all_results["physical_interactions"][
        f"mosei_{seed}"
    ] = joint_result

    save(f"mosei_summary_seed_{seed}.json",{
        "text_only":text_result,
        "physical_joint_deletion":joint_result
    })

    print("TEXT ONLY:",json.dumps(text_result),
          flush=True)

    print("JOINT DELETION:",json.dumps(joint_result),
          flush=True)

    save("progress.json",all_results)

    del model,cache,samples,rows
    del text_records,interaction_records

    gc.collect()
    torch.cuda.empty_cache()

aggregate = {}

for dataset,seeds in [
    ("chsims",CH_SEEDS),
    ("mosei",MO_SEEDS)
]:

    per_seed = [
        all_results["text_only"][f"{dataset}_{s}"]
        for s in seeds
    ]

    aggregate[dataset] = {
        k:stats([r[k]["mean"] for r in per_seed])
        for k in per_seed[0]
    }

joint = [
    all_results["physical_interactions"][f"mosei_{s}"]
    for s in MO_SEEDS
]

aggregate["mosei_joint_deletion"] = {
    "mean_absolute_nonadditivity":stats([
        r["absolute_nonadditivity"]["mean"]
        for r in joint
    ]),
    "fraction_abs_ge_001":stats([
        r["fraction_abs_ge_001"]
        for r in joint
    ]),
    "fraction_abs_ge_005":stats([
        r["fraction_abs_ge_005"]
        for r in joint
    ])
}

all_results["aggregate"] = aggregate

all_results["limitations"] = [
    "Text-only is frozen-model modality ablation.",
    "Full deletion reference used for both attribution conditions.",
    "CH-SIMS visual residual disabled in text-only condition.",
    "CH-SIMS text-only B0 shared across residual seeds.",
    "Nonadditivity does not prove semantic interaction modeling.",
    "No predictor training or selection."
]

save("final_missing_summary.json",all_results)

print("\n===== FINAL RESULTS =====")

print(json.dumps(aggregate,indent=2))

print("\n===== FINAL MISSING EXPERIMENTS COMPLETE =====")
print("SAVED:",OUT)
print("NO PREDICTOR TRAINING")

