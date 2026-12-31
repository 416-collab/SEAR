import argparse, json, math, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_cser_core import CSEREvidenceDataset, make_collate, move_batch, metrics
from scripts.train_text_conditioned_nonverbal_suite import make_model

VISION_CKPT = Path("outputs/cser_text_conditioned/mosi/vision_reference/seed_42/checkpoint.pt")
TEXT_CACHE = Path("data/evidence/mosi_robust_evidence.pt")
OUT_DIR = Path("outputs/cser_relation_graph/mosi")

REL_NAMES = {0: "IRRELEVANT", 1: "NEUTRAL", 2: "SUPPORT", 3: "CONTRADICT"}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def thresholds(ds):
    s, v = [], []
    for i in range(len(ds)):
        qvr = ds[i]["text_qvr"]
        if qvr.numel() == 0:
            continue
        q = qvr[:, 0].numpy()
        val = qvr[:, 1].numpy()
        r = qvr[:, 2].numpy()
        s.extend((q * r).tolist())
        v.extend(np.abs(val).tolist())
    s = np.asarray(s, float)
    v = np.asarray(v, float)
    s = s[s > 0]
    v = v[v > 0]
    return float(np.quantile(s, .25)), float(np.quantile(v, .25))


def load_vision_core(ds, device):
    core = make_model(ds, device)
    ckpt = torch.load(VISION_CKPT, map_location=device, weights_only=False)
    core.load_state_dict(ckpt["model"])
    core.eval()
    for p in core.parameters():
        p.requires_grad = False
    return core


class RelationGraph(nn.Module):
    def __init__(self, vision_core, text_dim, rel_thr, neu_thr):
        super().__init__()
        self.vision_core = vision_core
        self.register_buffer("rel_thr", torch.tensor(float(rel_thr)))
        self.register_buffer("neu_thr", torch.tensor(float(neu_thr)))
        self.type_emb = nn.Embedding(2, 8)
        self.rel_emb = nn.Embedding(4, 16)

        self.text_proj = nn.Sequential(
            nn.Linear(text_dim + 11, 128),
            nn.GELU(),
            nn.LayerNorm(128)
        )

        self.message = nn.Sequential(
            nn.Linear(128 * 4 + 16, 128),
            nn.GELU(),
            nn.Dropout(.2),
            nn.Linear(128, 128),
            nn.GELU()
        )

        self.gate = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        self.value = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Tanh()
        )

        self.scale = nn.Parameter(torch.tensor(.02))

    def vision_reference(self, batch):
        with torch.no_grad():
            q = self.vision_core.target_projection(batch["target_embedding"])

            vn = self.vision_core.vision_projection(
                torch.cat(
                    [
                        batch["vision_embeddings"],
                        batch["vision_positions"]
                    ],
                    -1
                )
            )

            vo = self.vision_core.vision_branch(
                q,
                vn,
                batch["vision_mask"]
            )

            logit = self.vision_core.vision_selector(
                q,
                vo["summary"]
            )

            neg = torch.full_like(
                logit,
                -1e4
            )

            logit = torch.where(
                vo["presence"] > 0,
                logit,
                neg
            )

            w = torch.softmax(
                torch.stack(
                    [
                        torch.zeros_like(logit),
                        logit
                    ],
                    -1
                ),
                -1
            )

            delta = (
                w[:, 1]
                * vo["delta"]
            )

            pred = (
                batch["base_prediction"]
                + self.vision_core.correction_scale.detach()
                * delta
            )

        return pred, q.detach(), w[:, 1].detach()

    def relation_ids(self, qvr, mask, ref_pred):
        q = qvr[:, :, 0]
        v = qvr[:, :, 1]
        r = qvr[:, :, 2]

        strength = (
            q.clamp(0, 1)
            * r.clamp(0, 1)
        )

        rel = torch.zeros_like(
            q,
            dtype=torch.long
        )

        relevant = (
            mask
            & (
                strength
                > self.rel_thr
            )
        )

        neutral = (
            relevant
            & (
                v.abs()
                <= self.neu_thr
            )
        )

        nonneutral = (
            relevant
            & ~neutral
        )

        aligned = (
            v
            * ref_pred.unsqueeze(1)
            > 0
        )

        rel[neutral] = 1
        rel[nonneutral & aligned] = 2
        rel[nonneutral & ~aligned] = 3

        return rel, strength, v

    def forward(self, batch, text_mask=None):
        if text_mask is None:
            text_mask = batch["text_mask"]

        ref_pred, query, vision_weight = self.vision_reference(
            batch
        )

        rel, strength, valence = self.relation_ids(
            batch["text_qvr"],
            text_mask,
            ref_pred
        )

        nodes = self.text_proj(
            torch.cat(
                [
                    batch["text_embeddings"],
                    batch["text_qvr"],
                    self.type_emb(
                        batch["text_type_ids"]
                    )
                ],
                -1
            )
        )

        q = query.unsqueeze(1).expand(
            -1,
            nodes.shape[1],
            -1
        )

        x = torch.cat(
            [
                q,
                nodes,
                q * nodes,
                torch.abs(q - nodes),
                self.rel_emb(rel)
            ],
            -1
        )

        msg = self.message(x)

        gate = self.gate(
            msg
        ).squeeze(-1)

        value = self.value(
            msg
        ).squeeze(-1)

        active = (
            text_mask
            & (
                rel != 0
            )
        )

        contrib = (
            active.float()
            * strength
            * gate
            * value
        )

        denom = (
            active.float()
            * strength
        ).sum(1).clamp(
            min=1.0
        )

        raw = (
            contrib.sum(1)
            / denom
        )

        raw = (
            raw
            * active.any(1).float()
        )

        correction = (
            self.scale
            * raw
        )

        pred = (
            ref_pred
            + correction
        )

        return {
            "prediction": pred,
            "reference_prediction": ref_pred,
            "correction": correction,
            "node_contribution": contrib,
            "node_gate": gate,
            "relation_ids": rel,
            "active_mask": active,
            "strength": strength,
            "valence": valence,
            "vision_weight": vision_weight
        }


def eval_model(model, loader, device, relation_filter=None):
    preds, refs, labels, corrs = [], [], [], []

    counts = {
        name: 0
        for name in REL_NAMES.values()
    }

    model.eval()

    with torch.no_grad():
        for batch in loader:
            batch = move_batch(
                batch,
                device
            )

            out = model(
                batch
            )

            if relation_filter is not None:
                rid = {
                    "neutral": 1,
                    "support": 2,
                    "contradict": 3
                }[
                    relation_filter
                ]

                filt = (
                    batch["text_mask"]
                    & (
                        out["relation_ids"]
                        == rid
                    )
                )

                out = model(
                    batch,
                    filt
                )

            preds += out[
                "prediction"
            ].cpu().tolist()

            refs += out[
                "reference_prediction"
            ].cpu().tolist()

            labels += batch[
                "label"
            ].cpu().tolist()

            corrs += out[
                "correction"
            ].abs().cpu().tolist()

            for rid, name in REL_NAMES.items():
                counts[name] += int(
                    (
                        (
                            out["relation_ids"]
                            == rid
                        )
                        & batch["text_mask"]
                    )
                    .sum()
                    .cpu()
                )

    m = metrics(
        preds,
        labels
    )

    r = metrics(
        refs,
        labels
    )

    m["reference_mae"] = r["mae"]
    m["reference_corr"] = r["corr"]

    m["mean_abs_correction"] = float(
        np.mean(
            corrs
        )
    )

    m["relation_counts"] = counts

    return m


def train_epoch(model, loader, device, optimizer):
    model.train()

    loss_fn = nn.SmoothL1Loss()

    total = 0.0
    n_total = 0

    for batch in loader:
        batch = move_batch(
            batch,
            device
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        out = model(
            batch
        )

        loss = loss_fn(
            out["prediction"],
            batch["label"]
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            [
                p
                for p in model.parameters()
                if p.requires_grad
            ],
            1.0
        )

        optimizer.step()

        n = batch[
            "label"
        ].shape[0]

        total += (
            loss.detach().item()
            * n
        )

        n_total += n

    return (
        total
        / n_total
    )


def null_test(model, loader, device):
    batch = move_batch(
        next(
            iter(
                loader
            )
        ),
        device
    )

    empty = torch.zeros_like(
        batch["text_mask"]
    )

    model.eval()

    with torch.no_grad():
        out = model(
            batch,
            empty
        )

    diff = float(
        (
            out["prediction"]
            - out["reference_prediction"]
        )
        .abs()
        .max()
        .cpu()
    )

    corr = float(
        out["correction"]
        .abs()
        .max()
        .cpu()
    )

    ok = (
        diff <= 1e-7
        and corr <= 1e-7
    )

    print(
        "GRAPH NULL-INVARIANCE"
    )

    print(
        "max_graph_vs_reference_diff=",
        f"{diff:.12f}"
    )

    print(
        "max_graph_correction=",
        f"{corr:.12f}"
    )

    print(
        "PASSED=",
        ok
    )

    if not ok:
        raise RuntimeError(
            "Graph null-invariance failed"
        )


def faithfulness(model, loader, device):
    top_c = []
    bot_c = []
    top_e = []
    bot_e = []
    wins = []

    model.eval()

    with torch.no_grad():
        for batch in loader:
            batch = move_batch(
                batch,
                device
            )

            out = model(
                batch
            )

            top_mask = batch[
                "text_mask"
            ].clone()

            bot_mask = batch[
                "text_mask"
            ].clone()

            valid = []

            for i in range(
                out["active_mask"].shape[0]
            ):
                ids = torch.where(
                    out["active_mask"][i]
                )[0]

                if len(ids) < 2:
                    valid.append(
                        False
                    )
                    continue

                vals = out[
                    "node_contribution"
                ][
                    i,
                    ids
                ].abs()

                top = int(
                    ids[
                        torch.argmax(
                            vals
                        )
                    ]
                )

                bot = int(
                    ids[
                        torch.argmin(
                            vals
                        )
                    ]
                )

                top_mask[
                    i,
                    top
                ] = False

                bot_mask[
                    i,
                    bot
                ] = False

                valid.append(
                    True
                )

            top_out = model(
                batch,
                top_mask
            )

            bot_out = model(
                batch,
                bot_mask
            )

            for i, ok in enumerate(
                valid
            ):
                if not ok:
                    continue

                p = float(
                    out["prediction"][i].cpu()
                )

                pt = float(
                    top_out["prediction"][i].cpu()
                )

                pb = float(
                    bot_out["prediction"][i].cpu()
                )

                y = float(
                    batch["label"][i].cpu()
                )

                tc = abs(
                    p - pt
                )

                bc = abs(
                    p - pb
                )

                top_c.append(
                    tc
                )

                bot_c.append(
                    bc
                )

                top_e.append(
                    abs(
                        y - pt
                    )
                    - abs(
                        y - p
                    )
                )

                bot_e.append(
                    abs(
                        y - pb
                    )
                    - abs(
                        y - p
                    )
                )

                wins.append(
                    float(
                        tc > bc
                    )
                )

    if not top_c:
        return {
            "samples": 0
        }

    top_c = np.asarray(
        top_c
    )

    bot_c = np.asarray(
        bot_c
    )

    top_e = np.asarray(
        top_e
    )

    bot_e = np.asarray(
        bot_e
    )

    return {
        "samples": len(
            top_c
        ),
        "mean_top_prediction_change": float(
            top_c.mean()
        ),
        "mean_bottom_prediction_change": float(
            bot_c.mean()
        ),
        "top_bottom_change_ratio": float(
            top_c.mean()
            / (
                bot_c.mean()
                + 1e-12
            )
        ),
        "fraction_top_gt_bottom": float(
            np.mean(
                wins
            )
        ),
        "mean_top_removal_error_change": float(
            top_e.mean()
        ),
        "mean_bottom_removal_error_change": float(
            bot_e.mean()
        )
    }


def metadata_map():
    cache = torch.load(
        TEXT_CACHE,
        map_location="cpu",
        weights_only=False
    )[
        "splits"
    ][
        "valid"
    ]

    return {
        str(
            x["id"]
        ): x[
            "metadata"
        ]
        for x in cache
    }


def export_graph(model, loader, device, path):
    meta = metadata_map()
    rows = []

    model.eval()

    with torch.no_grad():
        for batch in loader:
            batch = move_batch(
                batch,
                device
            )

            out = model(
                batch
            )

            for i, raw_id in enumerate(
                batch["ids"]
            ):
                sid = str(
                    raw_id
                )

                count = int(
                    batch[
                        "text_mask"
                    ][
                        i
                    ]
                    .sum()
                    .cpu()
                )

                nodes = []

                for j in range(
                    count
                ):
                    item = meta[
                        sid
                    ][
                        j
                    ]

                    rid = int(
                        out[
                            "relation_ids"
                        ][
                            i,
                            j
                        ].cpu()
                    )

                    nodes.append(
                        {
                            "surface": item[
                                "surface"
                            ],
                            "canonical": item[
                                "canonical"
                            ],
                            "type": item[
                                "type"
                            ],
                            "q": float(
                                batch[
                                    "text_qvr"
                                ][
                                    i,
                                    j,
                                    0
                                ].cpu()
                            ),
                            "v": float(
                                batch[
                                    "text_qvr"
                                ][
                                    i,
                                    j,
                                    1
                                ].cpu()
                            ),
                            "r": float(
                                batch[
                                    "text_qvr"
                                ][
                                    i,
                                    j,
                                    2
                                ].cpu()
                            ),
                            "relation": REL_NAMES[
                                rid
                            ],
                            "graph_contribution": float(
                                out[
                                    "node_contribution"
                                ][
                                    i,
                                    j
                                ].cpu()
                            ),
                            "graph_gate": float(
                                out[
                                    "node_gate"
                                ][
                                    i,
                                    j
                                ].cpu()
                            )
                        }
                    )

                rows.append(
                    {
                        "id": sid,
                        "label": float(
                            batch[
                                "label"
                            ][
                                i
                            ].cpu()
                        ),
                        "vision_reference_prediction": float(
                            out[
                                "reference_prediction"
                            ][
                                i
                            ].cpu()
                        ),
                        "graph_prediction": float(
                            out[
                                "prediction"
                            ][
                                i
                            ].cpu()
                        ),
                        "nodes": nodes
                    }
                )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w"
    ) as f:
        json.dump(
            {
                "split": "valid",
                "samples": rows
            },
            f,
            indent=2
        )


def train_seed(
    seed,
    train_ds,
    valid_ds,
    collate,
    device,
    args,
    rel_thr,
    neu_thr
):
    seed_all(
        seed
    )

    g = torch.Generator()
    g.manual_seed(
        seed
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
        generator=g
    )

    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    )

    model = RelationGraph(
        load_vision_core(
            train_ds,
            device
        ),
        train_ds.text_dim,
        rel_thr,
        neu_thr
    ).to(
        device
    )

    if seed == args.seeds[
        0
    ]:
        null_test(
            model,
            valid_loader,
            device
        )

    optimizer = torch.optim.AdamW(
        [
            p
            for p in model.parameters()
            if p.requires_grad
        ],
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    out_dir = OUT_DIR / f"seed_{seed}"

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best = math.inf
    best_epoch = 0
    wait = 0

    print()
    print(
        "=" * 72
    )

    print(
        "RELATION GRAPH SEED:",
        seed
    )

    print(
        "=" * 72
    )

    for epoch in range(
        1,
        args.epochs + 1
    ):
        tr = train_epoch(
            model,
            train_loader,
            device,
            optimizer
        )

        va = eval_model(
            model,
            valid_loader,
            device
        )

        print(
            f"seed={seed} "
            f"epoch={epoch:02d} "
            f"train={tr:.6f} "
            f"val={va['mae']:.6f} "
            f"reference={va['reference_mae']:.6f} "
            f"gain={va['reference_mae'] - va['mae']:+.6f} "
            f"correction={va['mean_abs_correction']:.6f} "
            f"scale={float(model.scale.detach()):.5f}"
        )

        if (
            va["mae"]
            < best
            - 1e-6
        ):
            best = va[
                "mae"
            ]

            best_epoch = epoch

            wait = 0

            torch.save(
                {
                    "model": model.state_dict(),
                    "seed": seed,
                    "epoch": epoch,
                    "validation": va
                },
                out_dir
                / "checkpoint.pt"
            )
        else:
            wait += 1

        if (
            wait
            >= args.patience
        ):
            break

    ckpt = torch.load(
        out_dir
        / "checkpoint.pt",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        ckpt[
            "model"
        ]
    )

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "full": eval_model(
            model,
            valid_loader,
            device
        ),
        "support_only": eval_model(
            model,
            valid_loader,
            device,
            "support"
        ),
        "contradict_only": eval_model(
            model,
            valid_loader,
            device,
            "contradict"
        ),
        "neutral_only": eval_model(
            model,
            valid_loader,
            device,
     
       "neutral"
        ),
        "faithfulness": faithfulness(
            model,
            valid_loader,
            device
        ),
        "checkpoint": str(
            out_dir
            / "checkpoint.pt"
        )
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gpu",
        type=int,
        default=0
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[
            1,
            42,
            2026
        ]
    )

    args = parser.parse_args()

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    train_ds = CSEREvidenceDataset(
        "train"
    )

    valid_ds = CSEREvidenceDataset(
        "valid"
    )

    collate = make_collate(
        train_ds.text_dim,
        train_ds.audio_dim,
        train_ds.vision_dim
    )

    rel_thr, neu_thr = thresholds(
        train_ds
    )

    print(
        "TRAIN-DERIVED GRAPH THRESHOLDS"
    )

    print(
        "relevance=",
        f"{rel_thr:.12f}"
    )

    print(
        "neutral=",
        f"{neu_thr:.12f}"
    )

    results = [
        train_seed(
            seed,
            train_ds,
            valid_ds,
            collate,
            device,
            args,
            rel_thr,
            neu_thr
        )
        for seed in args.seeds
    ]

    gains = np.asarray(
        [
            x[
                "full"
            ][
                "reference_mae"
            ]
            - x[
                "full"
            ][
                "mae"
            ]
            for x in results
        ],
        float
    )

    wins = int(
        np.sum(
            gains > 0
        )
    )

    meaningful = int(
        np.sum(
            gains >= .001
        )
    )

    mean_gain = float(
        gains.mean()
    )

    std_gain = float(
        gains.std(
            ddof=1
        )
        if len(
            gains
        ) > 1
        else 0.0
    )

    keep = bool(
        mean_gain >= .001
        and wins >= 2
    )

    best = min(
        results,
        key=lambda x: x[
            "full"
        ][
            "mae"
        ]
    )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_path = OUT_DIR / "relation_graph_suite.json"

    with summary_path.open(
        "w"
    ) as f:
        json.dump(
            {
                "test_evaluated": False,
                "relevance_threshold": rel_thr,
                "neutral_threshold": neu_thr,
                "mean_gain": mean_gain,
                "std_gain": std_gain,
                "wins": wins,
                "meaningful_wins_ge_0_001": meaningful,
                "keep_graph_in_predictive_path": keep,
                "best_seed": best[
                    "seed"
                ],
                "results": results
            },
            f,
            indent=2
        )

    best_model = RelationGraph(
        load_vision_core(
            train_ds,
            device
        ),
        train_ds.text_dim,
        rel_thr,
        neu_thr
    ).to(
        device
    )

    ckpt = torch.load(
        best[
            "checkpoint"
        ],
        map_location=device,
        weights_only=False
    )

    best_model.load_state_dict(
        ckpt[
            "model"
        ]
    )

    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    )

    explanation_path = OUT_DIR / "validation_graph_explanations.json"

    export_graph(
        best_model,
        valid_loader,
        device,
        explanation_path
    )

    print()
    print(
        "=" * 72
    )

    print(
        "RELATION GRAPH DECISION"
    )

    print(
        "=" * 72
    )

    for x in results:
        full = x[
            "full"
        ]

        print(
            f"seed={x['seed']} "
            f"reference={full['reference_mae']:.6f} "
            f"graph={full['mae']:.6f} "
            f"gain={full['reference_mae'] - full['mae']:+.6f} "
            f"epoch={x['best_epoch']}"
        )

    print(
        "MEAN GAIN:",
        f"{mean_gain:+.6f}"
    )

    print(
        "STD GAIN:",
        f"{std_gain:.6f}"
    )

    print(
        "WINS:",
        f"{wins}/{len(results)}"
    )

    print(
        "GAINS >= 0.001:",
        f"{meaningful}/{len(results)}"
    )

    print(
        "KEEP GRAPH:",
        keep
    )

    print()
    print(
        "BEST-SEED RELATION ABLATION"
    )

    print(
        "seed:",
        best[
            "seed"
        ]
    )

    for key in [
        "full",
        "support_only",
        "contradict_only",
        "neutral_only"
    ]:
        x = best[
            key
        ]

        print(
            f"{key:16s} "
            f"MAE={x['mae']:.6f} "
            f"reference={x['reference_mae']:.6f} "
            f"gain={x['reference_mae'] - x['mae']:+.6f}"
        )

    print()
    print(
        "GRAPH FAITHFULNESS"
    )

    print(
        json.dumps(
            best[
                "faithfulness"
            ],
            indent=2
        )
    )

    print()
    print(
        "BEST-SEED RELATION COUNTS"
    )

    print(
        json.dumps(
            best[
                "full"
            ][
                "relation_counts"
            ],
            indent=2
        )
    )

    print()
    print(
        "TEST EVALUATED:",
        False
    )

    print(
        "SUMMARY OUTPUT:",
        summary_path
    )

    print(
        "EXPLANATION OUTPUT:",
        explanation_path
    )


if __name__ == "__main__":
    main()
