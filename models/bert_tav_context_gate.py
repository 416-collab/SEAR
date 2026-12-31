import torch
import torch.nn as nn

from models.bert_tav_regression import BertTAVRegression


class BertTAVContextGateRegression(
    BertTAVRegression
):
    def __init__(
        self,
        bert_path,
        audio_dim,
        vision_dim,
        av_hidden=64,
        av_out=128,
        text_out=256,
        fusion_dim=256,
        dropout=0.3
    ):
        super().__init__(
            bert_path=bert_path,
            audio_dim=audio_dim,
            vision_dim=vision_dim,
            av_hidden=av_hidden,
            av_out=av_out,
            text_out=text_out,
            fusion_dim=fusion_dim,
            dropout=dropout
        )

        self.gate = nn.Sequential(
            nn.Linear(
                text_out * 4 + 3,
                256
            ),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

        self.context_fusion = nn.Sequential(
            nn.Linear(
                text_out * 2,
                fusion_dim
            ),
            nn.LayerNorm(
                fusion_dim
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                fusion_dim,
                1
            )
        )

        self.context_scale = nn.Parameter(
            torch.tensor(0.05)
        )

    def encode_text(self, text_bert):
        input_ids = text_bert[:, 0, :].long()
        attention_mask = text_bert[:, 1, :].long()
        token_type_ids = text_bert[:, 2, :].long()

        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        return self.text_proj(
            out.last_hidden_state[:, 0, :]
        )

    def encode_contexts(
        self,
        context_text_bert
    ):
        b, k, c, l = context_text_bert.shape

        flat = context_text_bert.reshape(
            b * k,
            c,
            l
        )

        input_ids = flat[:, 0, :].long()
        attention_mask = flat[:, 1, :].long()
        token_type_ids = flat[:, 2, :].long()

        valid = attention_mask.sum(
            dim=1
        ) > 0

        features = torch.zeros(
            b * k,
            768,
            device=flat.device
        )

        if valid.any():
            out = self.bert(
                input_ids=input_ids[valid],
                attention_mask=attention_mask[valid],
                token_type_ids=token_type_ids[valid]
            )

            features[valid] = (
                out.last_hidden_state[
                    :, 0, :
                ]
            )

        features = self.text_proj(
            features
        )

        return features.reshape(
            b,
            k,
            -1
        )

    def forward(
        self,
        text_bert,
        audio,
        vision,
        audio_lengths,
        vision_lengths,
        context_text_bert,
        context_mask,
        context_similarity,
        context_distance,
        context_rank,
        return_gates=False
    ):
        ht = self.encode_text(
            text_bert
        )

        ha = self.audio_encoder(
            audio,
            audio_lengths
        )

        hv = self.vision_encoder(
            vision,
            vision_lengths
        )

        text_score = self.text_head(
            ht
        ).squeeze(-1)

        delta = self.fusion(
            torch.cat(
                [ht, ha, hv],
                dim=-1
            )
        ).squeeze(-1)

        hc = self.encode_contexts(
            context_text_bert
        )

        b, k, d = hc.shape

        target = ht.unsqueeze(1).expand(
            -1,
            k,
            -1
        )

        similarity = context_similarity.unsqueeze(
            -1
        )

        distance = torch.log1p(
            context_distance
        ).unsqueeze(-1)

        rank = context_rank.unsqueeze(
            -1
        )

        gate_input = torch.cat(
            [
                target,
                hc,
                target * hc,
                torch.abs(target - hc),
                similarity,
                distance,
                rank
            ],
            dim=-1
        )

        gates = torch.sigmoid(
            self.gate(
                gate_input
            ).squeeze(-1)
        )

        gates = gates * context_mask

        weights = gates / (
            gates.sum(
                dim=1,
                keepdim=True
            ) + 1e-8
        )

        context_vector = (
            hc
            * weights.unsqueeze(-1)
        ).sum(
            dim=1
        )

        context_delta = self.context_fusion(
            torch.cat(
                [ht, context_vector],
                dim=-1
            )
        ).squeeze(-1)

        has_context = (
            context_mask.sum(
                dim=1
            ) > 0
        ).float()

        output = (
            text_score
            + self.delta_scale * delta
            + self.context_scale
            * context_delta
            * has_context
        )

        if return_gates:
            return output, gates, weights

        return output
