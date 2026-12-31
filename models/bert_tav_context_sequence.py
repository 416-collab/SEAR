import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.bert_tav_regression import BertTAVRegression


class BertTAVContextSequenceRegression(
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
        dropout=0.3,
        k=5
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

        self.k = k
        self.text_out = text_out

        self.source_embedding = nn.Embedding(
            3,
            8
        )

        pair_input = (
            text_out * 4
            + 8
            + 6
        )

        self.pair_projection = nn.Sequential(
            nn.Linear(
                pair_input,
                text_out
            ),
            nn.LayerNorm(
                text_out
            ),
            nn.GELU(),
            nn.Dropout(
                0.2
            )
        )

        self.target_projection = nn.Sequential(
            nn.Linear(
                text_out,
                text_out
            ),
            nn.LayerNorm(
                text_out
            ),
            nn.GELU()
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(
                1,
                k + 1,
                text_out
            )
        )

        nn.init.normal_(
            self.position_embedding,
            std=0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=text_out,
            nhead=8,
            dim_feedforward=512,
            dropout=0.2,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.context_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.context_gate = nn.Sequential(
            nn.Linear(
                text_out * 3,
                128
            ),
            nn.GELU(),
            nn.Dropout(
                0.2
            ),
            nn.Linear(
                128,
                1
            ),
            nn.Sigmoid()
        )

        self.context_residual = nn.Sequential(
            nn.Linear(
                text_out * 4,
                256
            ),
            nn.LayerNorm(
                256
            ),
            nn.GELU(),
            nn.Dropout(
                0.2
            ),
            nn.Linear(
                256,
                64
            ),
            nn.GELU(),
            nn.Linear(
                64,
                1
            )
        )

        self.context_scale = nn.Parameter(
            torch.tensor(
                0.05
            )
        )

    def encode_text(
        self,
        text_bert
    ):
        input_ids = text_bert[
            :, 0, :
        ].long()

        attention_mask = text_bert[
            :, 1, :
        ].long()

        token_type_ids = text_bert[
            :, 2, :
        ].long()

        output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        return self.text_proj(
            output.last_hidden_state[
                :, 0, :
            ]
        )

    def encode_contexts(
        self,
        context_text_bert,
        context_mask
    ):
        b, k, c, l = (
            context_text_bert.shape
        )

        flat = context_text_bert.reshape(
            b * k,
            c,
            l
        )

        flat_mask = context_mask.reshape(
            b * k
        ) > 0

        result = torch.zeros(
            b * k,
            self.text_out,
            device=context_text_bert.device
        )

        if flat_mask.any():
            result[
                flat_mask
            ] = self.encode_text(
                flat[
                    flat_mask
                ]
            )

        return result.reshape(
            b,
            k,
            self.text_out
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
        context_semantic_rank,
        context_recent_rank,
        context_source,
        return_details=False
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
        ).squeeze(
            -1
        )

        multimodal_delta = self.fusion(
            torch.cat(
                [
                    ht,
                    ha,
                    hv
                ],
                dim=-1
            )
        ).squeeze(
            -1
        )

        base_prediction = (
            text_score
            + self.delta_scale
            * multimodal_delta
        )

        hc = self.encode_contexts(
            context_text_bert,
            context_mask
        )

        b, k, d = hc.shape

        target = ht.unsqueeze(
            1
        ).expand(
            -1,
            k,
            -1
        )

        target_sentiment = self.text_head(
            ht
        ).unsqueeze(
            1
        ).expand(
            -1,
            k,
            -1
        )

        context_sentiment = self.text_head(
            hc.reshape(
                b * k,
                d
            )
        ).reshape(
            b,
            k,
            1
        )

        conflict = torch.abs(
            target_sentiment
            - context_sentiment
        ) / 6.0

        agreement = torch.tanh(
            target_sentiment
            * context_sentiment
        )

        similarity = context_similarity.unsqueeze(
            -1
        )

        log_distance = (
            torch.log1p(
                context_distance
            )
            / math.log(
                64.0
            )
        ).unsqueeze(
            -1
        )

        semantic_reciprocal = torch.where(
            context_semantic_rank > 0,
            1.0
            / context_semantic_rank,
            torch.zeros_like(
                context_semantic_rank
            )
        ).unsqueeze(
            -1
        )

        recent_reciprocal = torch.where(
            context_recent_rank > 0,
            1.0
            / context_recent_rank,
            torch.zeros_like(
                context_recent_rank
            )
        ).unsqueeze(
            -1
        )

        source_embedding = self.source_embedding(
            context_source
        )

        pair_features = torch.cat(
            [
                target,
                hc,
                target * hc,
                torch.abs(
                    target - hc
                ),
                source_embedding,
                similarity,
                log_distance,
                semantic_reciprocal,
                recent_reciprocal,
                conflict,
                agreement
            ],
            dim=-1
        )

        context_tokens = self.pair_projection(
            pair_features
        )

        context_tokens = (
            context_tokens
            * context_mask.unsqueeze(
                -1
            )
        )

        target_token = self.target_projection(
            ht
        ).unsqueeze(
            1
        )

        sequence = torch.cat(
            [
                context_tokens,
                target_token
            ],
            dim=1
        )

        sequence = (
            sequence
            + self.position_embedding[
                :,
                :k + 1,
                :
            ]
        )

        target_valid = torch.ones(
            b,
            1,
            dtype=torch.bool,
            device=context_mask.device
        )

        valid_mask = torch.cat(
            [
                context_mask > 0,
                target_valid
            ],
            dim=1
        )

        encoded = self.context_encoder(
            sequence,
            src_key_padding_mask=(
                ~valid_mask
            )
        )

        contextual_target = encoded[
            :,
            -1,
            :
        ]

        difference = (
            contextual_target
            - ht
        )

        gate_input = torch.cat(
            [
                ht,
                contextual_target,
                torch.abs(
                    difference
                )
            ],
            dim=-1
        )

        gate = self.context_gate(
            gate_input
        ).squeeze(
            -1
        )

        has_context = (
            context_mask.sum(
                dim=1
            ) > 0
        ).float()

        residual_features = torch.cat(
            [
                ht,
                contextual_target,
                ht
                * contextual_target,
                torch.abs(
                    difference
                )
            ],
            dim=-1
        )

        correction = self.context_residual(
            residual_features
        ).squeeze(
            -1
        )

        correction = (
            self.context_scale
            * gate
            * has_context
            * correction
        )

        prediction = (
            base_prediction
            + correction
        )

        if return_details:
            return {
                "prediction": prediction,
                "base_prediction": base_prediction,
                "correction": correction,
                "gate": gate
            }

        return prediction
