import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_softmax(scores, mask):
    scores = scores.masked_fill(~mask, -1e4)
    weights = torch.softmax(scores, dim=-1)
    weights = weights * mask.float()
    denom = weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return weights / denom


class TextEvidenceBranch(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()

        d = hidden_dim * 3

        self.attention = nn.Sequential(
            nn.Linear(d, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

        self.magnitude = nn.Sequential(
            nn.Linear(d, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, query, nodes, qvr, mask):
        qx = query.unsqueeze(1).expand(-1, nodes.shape[1], -1)

        interaction = torch.cat(
            [
                nodes,
                nodes * qx,
                torch.abs(nodes - qx)
            ],
            dim=-1
        )

        scores = self.attention(interaction).squeeze(-1)
        attention = masked_softmax(scores, mask)

        magnitude = F.softplus(
            self.magnitude(interaction).squeeze(-1)
        )

        q = qvr[:, :, 0].clamp(0.0, 1.0)
        v = qvr[:, :, 1].clamp(-1.0, 1.0)
        r = qvr[:, :, 2].clamp(0.0, 1.0)

        strength = q * r * mask.float()

        contribution = (
            attention
            * strength
            * v
            * magnitude
        )

        delta = contribution.sum(dim=1)

        presence = (
            (mask & (strength > 0))
            .any(dim=1)
            .float()
        )

        delta = delta * presence

        return {
            "delta": delta,
            "attention": attention,
            "node_contribution": contribution,
            "presence": presence
        }


class LearnedEvidenceBranch(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()

        d = hidden_dim * 3

        self.attention = nn.Sequential(
            nn.Linear(d, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

        self.reliability = nn.Sequential(
            nn.Linear(d, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

        self.polarity = nn.Sequential(
            nn.Linear(d, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Tanh()
        )

        self.magnitude = nn.Sequential(
            nn.Linear(d, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, query, nodes, mask):
        qx = query.unsqueeze(1).expand(-1, nodes.shape[1], -1)

        interaction = torch.cat(
            [
                nodes,
                nodes * qx,
                torch.abs(nodes - qx)
            ],
            dim=-1
        )

        scores = self.attention(interaction).squeeze(-1)
        attention = masked_softmax(scores, mask)

        reliability = (
            self.reliability(interaction).squeeze(-1)
            * mask.float()
        )

        polarity = (
            self.polarity(interaction).squeeze(-1)
            * mask.float()
        )

        magnitude = (
            F.softplus(
                self.magnitude(interaction).squeeze(-1)
            )
            * mask.float()
        )

        contribution = (
            attention
            * reliability
            * polarity
            * magnitude
        )

        delta = contribution.sum(dim=1)

        presence = mask.any(dim=1).float()
        delta = delta * presence

        denom = mask.float().sum(dim=1).clamp(min=1.0)

        mean_reliability = (
            reliability.sum(dim=1)
            / denom
        )

        mean_abs_polarity = (
            polarity.abs().sum(dim=1)
            / denom
        )

        return {
            "delta": delta,
            "attention": attention,
            "node_contribution": contribution,
            "presence": presence,
            "mean_reliability": mean_reliability,
            "mean_abs_polarity": mean_abs_polarity
        }


class CSERNullInvariant(nn.Module):
    def __init__(
        self,
        text_dim,
        audio_dim,
        vision_dim,
        hidden_dim=128,
        dropout=0.2
    ):
        super().__init__()

        self.target_projection = nn.Sequential(
            nn.Linear(
                text_dim,
                hidden_dim,
                bias=False
            ),
            nn.LayerNorm(hidden_dim)
        )

        self.type_embedding = nn.Embedding(2, 8)

        self.text_projection = nn.Sequential(
            nn.Linear(
                text_dim + 3 + 8,
                hidden_dim
            ),
            nn.GELU(),
            nn.LayerNorm(hidden_dim)
        )

        self.audio_projection = nn.Sequential(
            nn.Linear(
                audio_dim + 2,
                hidden_dim
            ),
            nn.GELU(),
            nn.LayerNorm(hidden_dim)
        )

        self.vision_projection = nn.Sequential(
            nn.Linear(
                vision_dim + 2,
                hidden_dim
            ),
            nn.GELU(),
            nn.LayerNorm(hidden_dim)
        )

        self.text_branch = TextEvidenceBranch(
            hidden_dim,
            dropout
        )

        self.audio_branch = LearnedEvidenceBranch(
            hidden_dim,
            dropout
        )

        self.vision_branch = LearnedEvidenceBranch(
            hidden_dim,
            dropout
        )

        self.correction_scale = nn.Parameter(
            torch.tensor(0.05)
        )

    def forward(
        self,
        base_prediction,
        target_embedding,
        text_embeddings,
        text_qvr,
        text_type_ids,
        text_mask,
        audio_embeddings,
        audio_positions,
        audio_mask,
        vision_embeddings,
        vision_positions,
        vision_mask
    ):
        query = self.target_projection(
            target_embedding
        )

        text_nodes = self.text_projection(
            torch.cat(
                [
                    text_embeddings,
                    text_qvr,
                    self.type_embedding(
                        text_type_ids
                    )
                ],
                dim=-1
            )
        )

        audio_nodes = self.audio_projection(
            torch.cat(
                [
                    audio_embeddings,
                    audio_positions
                ],
                dim=-1
            )
        )

        vision_nodes = self.vision_projection(
            torch.cat(
                [
                    vision_embeddings,
                    vision_positions
                ],
                dim=-1
            )
        )

        text_output = self.text_branch(
            query,
            text_nodes,
            text_qvr,
            text_mask
        )

        audio_output = self.audio_branch(
            query,
            audio_nodes,
            audio_mask
        )

        vision_output = self.vision_branch(
            query,
            vision_nodes,
            vision_mask
        )

        raw_delta = (
            text_output["delta"]
            + audio_output["delta"]
            + vision_output["delta"]
        )

        any_evidence = (
            (
                text_output["presence"]
                + audio_output["presence"]
                + vision_output["presence"]
            )
            > 0
        ).float()

        raw_delta = raw_delta * any_evidence

        correction = (
            self.correction_scale
            * raw_delta
        )

        prediction = (
            base_prediction
            + correction
        )

        return {
            "prediction": prediction,
            "base_prediction": base_prediction,
            "correction": correction,
            "raw_delta": raw_delta,
            "correction_scale": self.correction_scale,
            "any_evidence": any_evidence,
            "text": text_output,
            "audio": audio_output,
            "vision": vision_output
        }
