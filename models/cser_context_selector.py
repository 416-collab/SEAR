import torch
import torch.nn as nn


def masked_softmax(scores, mask):
    scores = scores.masked_fill(~mask, -1e4)
    weights = torch.softmax(scores, dim=-1)
    weights = weights * mask.float()
    denom = weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return weights / denom


class ContextEncoder(nn.Module):
    def __init__(self, context_dim=256, feature_dim=4, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(context_dim + feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim)
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, query, embeddings, features, mask):
        nodes = self.projection(torch.cat([embeddings, features], dim=-1))
        q = query.unsqueeze(1).expand(-1, nodes.shape[1], -1)
        interaction = torch.cat([q, nodes, q * nodes, torch.abs(q - nodes)], dim=-1)
        attention = masked_softmax(self.attention(interaction).squeeze(-1), mask)
        summary = (attention.unsqueeze(-1) * nodes).sum(dim=1)
        presence = mask.any(dim=1).float()
        summary = summary * presence.unsqueeze(-1)
        return {"summary": summary, "attention": attention, "presence": presence}


class CSERContextSelector(nn.Module):
    def __init__(self, vision_core, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.vision_core = vision_core
        for p in self.vision_core.parameters():
            p.requires_grad = False

        self.context_encoder = ContextEncoder(256, 4, hidden_dim, dropout)
        self.adjustment = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        nn.init.zeros_(self.adjustment[-1].weight)
        nn.init.zeros_(self.adjustment[-1].bias)
        self.context_scale = nn.Parameter(torch.tensor(0.05))

    def forward(
        self,
        base_prediction,
        target_embedding,
        vision_embeddings,
        vision_positions,
        vision_mask,
        context_embeddings,
        context_features,
        context_mask
    ):
        with torch.no_grad():
            query = self.vision_core.target_projection(target_embedding)
            vision_nodes = self.vision_core.vision_projection(
                torch.cat([vision_embeddings, vision_positions], dim=-1)
            )
            vision_output = self.vision_core.vision_branch(query, vision_nodes, vision_mask)
            vision_logit = self.vision_core.vision_selector(query, vision_output["summary"])
            negative = torch.full_like(vision_logit, -1e4)
            vision_logit = torch.where(vision_output["presence"] > 0, vision_logit, negative)
            ref_weights = torch.softmax(
                torch.stack([torch.zeros_like(vision_logit), vision_logit], dim=-1),
                dim=-1
            )
            ref_delta = ref_weights[:, 1] * vision_output["delta"]
            ref_correction = self.vision_core.correction_scale.detach() * ref_delta
            ref_prediction = base_prediction + ref_correction

        context = self.context_encoder(
            query.detach(),
            context_embeddings,
            context_features,
            context_mask
        )
        summary = context["summary"]
        interaction = torch.cat(
            [
                query.detach(),
                summary,
                query.detach() * summary,
                torch.abs(query.detach() - summary)
            ],
            dim=-1
        )
        adjustment = self.adjustment(interaction).squeeze(-1) * context["presence"]
        conditioned_logit = vision_logit.detach() + self.context_scale * adjustment
        weights = torch.softmax(
            torch.stack([torch.zeros_like(conditioned_logit), conditioned_logit], dim=-1),
            dim=-1
        )
        raw_delta = weights[:, 1] * vision_output["delta"].detach()
        correction = self.vision_core.correction_scale.detach() * raw_delta
        prediction = base_prediction + correction

        return {
            "prediction": prediction,
            "reference_prediction": ref_prediction,
            "context_adjustment": adjustment,
            "context_attention": context["attention"],
            "context_presence": context["presence"],
            "reference_vision_weight": ref_weights[:, 1],
            "conditioned_vision_weight": weights[:, 1],
            "context_scale": self.context_scale
        }
