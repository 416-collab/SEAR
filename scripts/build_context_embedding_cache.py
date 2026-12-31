import json
from pathlib import Path
import torch

TEXT_CACHE = Path("data/evidence/mosi_robust_evidence.pt")
CONTEXT_JSON = Path("data/context/mosi_candidates_v3.json")
OUTPUT = Path("data/context/mosi_context_embedding_cache.pt")


def main():
    text_cache = torch.load(TEXT_CACHE, map_location="cpu", weights_only=False)["splits"]
    with CONTEXT_JSON.open("r") as f:
        context_data = json.load(f)

    output = {
        "dataset": "mosi",
        "representation": "frozen_b0_text_target_embedding",
        "protocol": "same_video_preceding_only",
        "feature_names": [
            "similarity",
            "recency_inverse_distance",
            "source_semantic",
            "source_recent"
        ],
        "splits": {}
    }

    audit = {}

    for split in ["train", "valid", "test"]:
        samples = text_cache[split]
        by_id = {str(sample["id"]): sample for sample in samples}
        candidates_by_target = context_data["splits"][split]

        rows = []
        total_candidates = 0
        zero_context = 0

        for sample in samples:
            target_id = str(sample["id"])
            candidates = candidates_by_target.get(target_id, [])

            embeddings = []
            features = []
            source_ids = []
            candidate_ids = []
            metadata = []

            for candidate in candidates:
                cid = str(candidate["id"])
                if cid not in by_id:
                    raise RuntimeError(f"Missing context ID {cid} for {target_id}")

                source = str(candidate["source"])
                distance = max(int(candidate["distance"]), 1)
                similarity = float(candidate["similarity"])

                embeddings.append(by_id[cid]["target_embedding"].float())
                features.append([
                    similarity,
                    1.0 / (1.0 + float(distance)),
                    float(source == "semantic"),
                    float(source == "recent")
                ])
                source_ids.append(0 if source == "semantic" else 1)
                candidate_ids.append(cid)
                metadata.append({
                    "id": cid,
                    "candidate_order": int(candidate["candidate_order"]),
                    "source": source,
                    "similarity": similarity,
                    "distance": distance,
                    "semantic_rank": int(candidate["semantic_rank"]),
                    "recent_rank": int(candidate["recent_rank"])
                })

            dim = int(sample["target_embedding"].shape[-1])

            if embeddings:
                emb = torch.stack(embeddings)
                feat = torch.tensor(features, dtype=torch.float32)
                src = torch.tensor(source_ids, dtype=torch.long)
            else:
                emb = torch.empty(0, dim, dtype=torch.float32)
                feat = torch.empty(0, 4, dtype=torch.float32)
                src = torch.empty(0, dtype=torch.long)
                zero_context += 1

            total_candidates += len(candidate_ids)
            rows.append({
                "id": target_id,
                "context_embeddings": emb,
                "context_features": feat,
                "source_ids": src,
                "candidate_ids": candidate_ids,
                "metadata": metadata
            })

        output["splits"][split] = rows
        audit[split] = {
            "samples": len(rows),
            "zero_context": zero_context,
            "total_candidates": total_candidates,
            "mean_candidates": total_candidates / max(len(rows), 1)
        }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, OUTPUT)

    print("CONTEXT CACHE AUDIT")
    print(json.dumps(audit, indent=2))
    print("OUTPUT:", OUTPUT)


if __name__ == "__main__":
    main()
