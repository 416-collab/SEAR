import torch
import torch.nn as nn


def masked_softmax(scores, mask, dim=-1):
    masked = scores.masked_fill(
        ~mask,
        -1e9
    )

    weights = torch.softmax(
        masked,
        dim=dim
    )

    weights = weights * mask.float()

    denom = weights.sum(
        dim=dim,
        keepdim=True
    ).clamp(
        min=1e-8
    )

    return weights / denom


class RelationEvidenceBlock(nn.Module):
    def __init__(
        self,
        hidden_dim,
        dropout
    ):
        super().__init__()

        interaction_dim = (
            hidden_dim * 4
        )

        self.score = nn.Sequential(
            nn.Linear(
                interaction_dim,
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

        self.value = nn.Sequential(
            nn.Linear(
                hidden_dim,
                hidden_dim
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            )
        )

        self.gate = nn.Sequential(
            nn.Linear(
                interaction_dim,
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

    def forward(
        self,
        target,
        nodes,
        mask,
        fixed_strength=None,
        learned_gate=False
    ):
        expanded_target = target.unsqueeze(
            1
        ).expand(
            -1,
            nodes.shape[1],
            -1
        )

        interaction = torch.cat(
            [
                expanded_target,
                nodes,
                expanded_target * nodes,
                torch.abs(
                    expanded_target
                    - nodes
                )
            ],
            dim=-1
        )

        scores = self.score(
            interaction
        ).squeeze(
            -1
        )

        attention = masked_softmax(
            scores,
            mask
        )

        values = self.value(
            nodes
        )

        if fixed_strength is not None:
            effective_weight = (
                attention
                * fixed_strength
                * mask.float()
            )

            message = torch.sum(
                effective_weight.unsqueeze(
                    -1
                )
                * values,
                dim=1
            )

            gate_value = fixed_strength.max(
                dim=1
            ).values

            gate_value = gate_value * (
                mask.any(
                    dim=1
                ).float()
            )

            return (
                message,
                attention,
                gate_value
            )

        pooled = torch.sum(
            attention.unsqueeze(
                -1
            )
            * values,
            dim=1
        )

        if learned_gate:
            gate_input = torch.cat(
                [
                    target,
                    pooled,
                    target * pooled,
                    torch.abs(
                        target
                        - pooled
                    )
                ],
                dim=-1
            )

            gate_value = self.gate(
                gate_input
            ).squeeze(
                -1
            )

            gate_value = gate_value * (
                mask.any(
                    dim=1
                ).float()
            )

            pooled = (
                pooled
                * gate_value.unsqueeze(
                    -1
                )
            )
        else:
            gate_value = mask.any(
                dim=1
            ).float()

        return (
            pooled,
            attention,
            gate_value
        )


class EvidenceReasoningLayer(nn.Module):
    def __init__(
        self,
        hidden_dim,
        dropout
    ):
        super().__init__()

        self.text_relation = (
            RelationEvidenceBlock(
                hidden_dim,
                dropout
            )
        )

        self.audio_relation = (
            RelationEvidenceBlock(
                hidden_dim,
                dropout
            )
        )

        self.vision_relation = (
            RelationEvidenceBlock(
                hidden_dim,
                dropout
            )
        )

        self.update = nn.Sequential(
            nn.Linear(
                hidden_dim * 4,
                hidden_dim * 2
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                hidden_dim * 2,
                hidden_dim
            )
        )

        self.norm = nn.LayerNorm(
            hidden_dim
        )

    def forward(
        self,
        target,
        text_nodes,
        text_mask,
        text_strength,
        audio_nodes,
        audio_mask,
        vision_nodes,
        vision_mask
    ):
        (
            text_message,
            text_attention,
            text_gate
        ) = self.text_relation(
            target,
            text_nodes,
            text_mask,
            fixed_strength=text_strength,
            learned_gate=False
        )

        (
            audio_message,
            audio_attention,
            audio_gate
        ) = self.audio_relation(
            target,
            audio_nodes,
            audio_mask,
            learned_gate=True
        )

        (
            vision_message,
            vision_attention,
            vision_gate
        ) = self.vision_relation(
            target,
            vision_nodes,
            vision_mask,
            learned_gate=True
        )

        update = self.update(
            torch.cat(
                [
                    target,
                    text_message,
                    audio_message,
                    vision_message
                ],
                dim=-1
            )
        )

        target = self.norm(
            target
            + update
        )

        aux = {
            "text_attention": (
                text_attention
            ),
            "audio_attention": (
                audio_attention
            ),
            "vision_attention": (
                vision_attention
            ),
            "text_gate": (
                text_gate
            ),
            "audio_gate": (
                audio_gate
            ),
            "vision_gate": (
                vision_gate
            )
        }

        return target, aux


class CSERCore(nn.Module):
    def __init__(
        self,
        text_dim,
        audio_dim,
        vision_dim,
        hidden_dim=256,
        dropout=0.2
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        self.target_projection = nn.Sequential(
            nn.Linear(
                text_dim,
                hidden_dim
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

        self.layers = nn.ModuleList(
            [
                EvidenceReasoningLayer(
                    hidden_dim,
                    dropout
                )
                for _ in range(
                    2
                )
            ]
        )

        self.correction_head = nn.Sequential(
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
        target = self.target_projection(
            target_embedding
        )

        initial_target = target

        type_embedding = self.type_embedding(
            text_type_ids
        )

        text_nodes = self.text_projection(
            torch.cat(
                [
                    text_embeddings,
                    text_qvr,
                    type_embedding
                ],
                dim=-1
            )
        )

        text_strength = (
            text_qvr[
                :,
                :,
                0
            ]
            * text_qvr[
                :,
                :,
                2
            ]
        )

        text_strength = (
            text_strength
            * text_mask.float()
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

        layer_aux = []

        for layer in self.layers:
            target, aux = layer(
                target,
                text_nodes,
                text_mask,
                text_strength,
                audio_nodes,
                audio_mask,
                vision_nodes,
                vision_mask
            )

            layer_aux.append(
                aux
            )

        correction_input = torch.cat(
            [
                initial_target,
                target,
                target
                - initial_target,
                torch.abs(
                    target
                    - initial_target
                )
            ],
            dim=-1
        )

        correction = self.correction_head(
            correction_input
        ).squeeze(
            -1
        )

        prediction = (
            base_prediction
            + self.correction_scale
            * correction
        )

        return {
            "prediction": prediction,
            "base_prediction": (
                base_prediction
            ),
            "correction": correction,
            "correction_scale": (
                self.correction_scale
            ),
            "layers": layer_aux
        }
