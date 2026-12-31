import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_softmax(scores, mask):
    scores = scores.masked_fill(
        ~mask,
        -1e4
    )

    weights = torch.softmax(
        scores,
        dim=-1
    )

    weights = (
        weights
        * mask.float()
    )

    denominator = weights.sum(
        dim=-1,
        keepdim=True
    ).clamp(
        min=1e-8
    )

    return (
        weights
        / denominator
    )


class TextEvidenceBranch(nn.Module):
    def __init__(
        self,
        hidden_dim,
        dropout
    ):
        super().__init__()

        d = hidden_dim * 3

        self.attention = nn.Sequential(
            nn.Linear(
                d,
                hidden_dim
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                hidden_dim,
                1
            )
        )

        self.magnitude = nn.Sequential(
            nn.Linear(
                d,
                hidden_dim
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                hidden_dim,
                1
            )
        )

    def forward(
        self,
        query,
        nodes,
        qvr,
        mask
    ):
        query_nodes = query.unsqueeze(
            1
        ).expand(
            -1,
            nodes.shape[1],
            -1
        )

        interaction = torch.cat(
            [
                nodes,
                nodes * query_nodes,
                torch.abs(
                    nodes
                    - query_nodes
                )
            ],
            dim=-1
        )

        attention = masked_softmax(
            self.attention(
                interaction
            ).squeeze(
                -1
            ),
            mask
        )

        magnitude = F.softplus(
            self.magnitude(
                interaction
            ).squeeze(
                -1
            )
        )

        q = qvr[
            :,
            :,
            0
        ].clamp(
            0.0,
            1.0
        )

        v = qvr[
            :,
            :,
            1
        ].clamp(
            -1.0,
            1.0
        )

        r = qvr[
            :,
            :,
            2
        ].clamp(
            0.0,
            1.0
        )

        strength = (
            q
            * r
            * mask.float()
        )

        contribution = (
            attention
            * strength
            * v
            * magnitude
        )

        presence = (
            (
                mask
                & (
                    strength
                    > 0
                )
            )
            .any(
                dim=1
            )
            .float()
        )

        delta = (
            contribution.sum(
                dim=1
            )
            * presence
        )

        summary_weight = (
            attention
            * strength
        )

        denominator = summary_weight.sum(
            dim=1,
            keepdim=True
        ).clamp(
            min=1e-8
        )

        summary = (
            (
                summary_weight.unsqueeze(
                    -1
                )
                * nodes
            )
            .sum(
                dim=1
            )
            / denominator
        )

        summary = (
            summary
            * presence.unsqueeze(
                -1
            )
        )

        return {
            "delta": delta,
            "summary": summary,
            "presence": presence,
            "attention": attention,
            "contribution": contribution
        }


class LearnedEvidenceBranch(nn.Module):
    def __init__(
        self,
        hidden_dim,
        dropout
    ):
        super().__init__()

        d = hidden_dim * 3

        self.attention = nn.Sequential(
            nn.Linear(
                d,
                hidden_dim
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                hidden_dim,
                1
            )
        )

        self.reliability = nn.Sequential(
            nn.Linear(
                d,
                hidden_dim
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                hidden_dim,
                1
            ),
            nn.Sigmoid()
        )

        self.polarity = nn.Sequential(
            nn.Linear(
                d,
                hidden_dim
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                hidden_dim,
                1
            ),
            nn.Tanh()
        )

        self.magnitude = nn.Sequential(
            nn.Linear(
                d,
                hidden_dim
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                hidden_dim,
                1
            )
        )

    def forward(
        self,
        query,
        nodes,
        mask
    ):
        query_nodes = query.unsqueeze(
            1
        ).expand(
            -1,
            nodes.shape[1],
            -1
        )

        interaction = torch.cat(
            [
                nodes,
                nodes * query_nodes,
                torch.abs(
                    nodes
                    - query_nodes
                )
            ],
            dim=-1
        )

        attention = masked_softmax(
            self.attention(
                interaction
            ).squeeze(
                -1
            ),
            mask
        )

        reliability = (
            self.reliability(
                interaction
            ).squeeze(
                -1
            )
            * mask.float()
        )

        polarity = (
            self.polarity(
                interaction
            ).squeeze(
                -1
            )
            * mask.float()
        )

        magnitude = (
            F.softplus(
                self.magnitude(
                    interaction
                ).squeeze(
                    -1
                )
            )
            * mask.float()
        )

        contribution = (
            attention
            * reliability
            * polarity
            * magnitude
        )

        presence = mask.any(
            dim=1
        ).float()

        delta = (
            contribution.sum(
                dim=1
            )
            * presence
        )

        summary_weight = (
            attention
            * reliability
        )

        denominator = summary_weight.sum(
            dim=1,
            keepdim=True
        ).clamp(
            min=1e-8
        )

        summary = (
            (
                summary_weight.unsqueeze(
                    -1
                )
                * nodes
            )
            .sum(
                dim=1
            )
            / denominator
        )

        summary = (
            summary
            * presence.unsqueeze(
                -1
            )
        )

        return {
            "delta": delta,
            "summary": summary,
            "presence": presence,
            "attention": attention,
            "contribution": contribution,
            "reliability": reliability,
            "polarity": polarity
        }


class ModalitySelector(nn.Module):
    def __init__(
        self,
        hidden_dim,
        dropout
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                hidden_dim * 4,
                hidden_dim
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                hidden_dim,
                1
            )
        )

        nn.init.zeros_(
            self.network[
                -1
            ].weight
        )

        nn.init.constant_(
            self.network[
                -1
            ].bias,
            -1.5
        )

    def forward(
        self,
        query,
        summary
    ):
        x = torch.cat(
            [
                query,
                summary,
                query * summary,
                torch.abs(
                    query
                    - summary
                )
            ],
            dim=-1
        )

        return self.network(
            x
        ).squeeze(
            -1
        )


class CSERSelectiveFusion(nn.Module):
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
            nn.LayerNorm(
                hidden_dim
            )
        )

        self.type_embedding = nn.Embedding(
            2,
            8
        )

        self.text_projection = nn.Sequential(
            nn.Linear(
                text_dim
                + 3
                + 8,
                hidden_dim
            ),
            nn.GELU(),
            nn.LayerNorm(
                hidden_dim
            )
        )

        self.audio_projection = nn.Sequential(
            nn.Linear(
                audio_dim
                + 2,
                hidden_dim
            ),
            nn.GELU(),
            nn.LayerNorm(
                hidden_dim
            )
        )

        self.vision_projection = nn.Sequential(
            nn.Linear(
                vision_dim
                + 2,
                hidden_dim
            ),
            nn.GELU(),
            nn.LayerNorm(
                hidden_dim
            )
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

        self.text_selector = ModalitySelector(
            hidden_dim,
            dropout
        )

        self.audio_selector = ModalitySelector(
            hidden_dim,
            dropout
        )

        self.vision_selector = ModalitySelector(
            hidden_dim,
            dropout
        )

        self.correction_scale = nn.Parameter(
            torch.tensor(
                0.05
            )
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

        text_logit = self.text_selector(
            query,
            text_output[
                "summary"
            ]
        )

        audio_logit = self.audio_selector(
            query,
            audio_output[
                "summary"
            ]
        )

        vision_logit = self.vision_selector(
            query,
            vision_output[
                "summary"
            ]
        )

        negative = torch.full_like(
            text_logit,
            -1e4
        )

        text_logit = torch.where(
            text_output[
                "presence"
            ] > 0,
            text_logit,
            negative
        )

        audio_logit = torch.where(
            audio_output[
                "presence"
            ] > 0,
            audio_logit,
            negative
        )

        vision_logit = torch.where(
            vision_output[
                "presence"
            ] > 0,
            vision_logit,
            negative
        )

        null_logit = torch.zeros_like(
            text_logit
        )

        modality_logits = torch.stack(
            [
                null_logit,
                text_logit,
                audio_logit,
                vision_logit
            ],
            dim=-1
        )

        modality_weights = torch.softmax(
            modality_logits,
            dim=-1
        )

        raw_delta = (
            modality_weights[
                :,
                1
            ]
            * text_output[
                "delta"
            ]
            + modality_weights[
                :,
                2
            ]
            * audio_output[
                "delta"
            ]
            + modality_weights[
                :,
                3
            ]
            * vision_output[
                "delta"
            ]
        )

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
            "modality_weights": modality_weights,
            "text": text_output,
            "audio": audio_output,
            "vision": vision_output
        }
