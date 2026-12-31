import torch
import torch.nn as nn

from models.bert_tav_regression import (
    BertTAVRegression
)


class BertTAVContextRegression(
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

        self.context_fusion = nn.Sequential(
            nn.Linear(
                text_out * 2,
                fusion_dim
            ),
            nn.LayerNorm(
                fusion_dim
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                fusion_dim,
                1
            )
        )

        self.context_scale = (
            nn.Parameter(
                torch.tensor(
                    0.05
                )
            )
        )

    def encode_context(
        self,
        context_text_bert,
        context_mask
    ):
        b, k, c, l = (
            context_text_bert.shape
        )

        flat = (
            context_text_bert
            .reshape(
                b * k,
                c,
                l
            )
        )

        input_ids = (
            flat[
                :, 0, :
            ].long()
        )

        attention_mask = (
            flat[
                :, 1, :
            ].long()
        )

        token_type_ids = (
            flat[
                :, 2, :
            ].long()
        )

        safe_mask = (
            attention_mask
            .sum(
                dim=1
            ) > 0
        )

        context_features = (
            torch.zeros(
                b * k,
                768,
                device=flat.device
            )
        )

        if safe_mask.any():
            out = self.bert(
                input_ids=input_ids[
                    safe_mask
                ],
                attention_mask=attention_mask[
                    safe_mask
                ],
                token_type_ids=token_type_ids[
                    safe_mask
                ]
            )

            context_features[
                safe_mask
            ] = (
                out.last_hidden_state[
                    :, 0, :
                ]
            )

        context_features = (
            self.text_proj(
                context_features
            )
        )

        context_features = (
            context_features
            .reshape(
                b,
                k,
                -1
            )
        )

        mask = (
            context_mask
            .unsqueeze(
                -1
            )
        )

        summed = (
            context_features
            * mask
        ).sum(
            dim=1
        )

        count = (
            mask.sum(
                dim=1
            )
            .clamp(
                min=1.0
            )
        )

        context_vector = (
            summed
            / count
        )

        return context_vector

    def forward(
        self,
        text_bert,
        audio,
        vision,
        audio_lengths,
        vision_lengths,
        context_text_bert,
        context_mask
    ):
        input_ids = (
            text_bert[
                :, 0, :
            ].long()
        )

        attention_mask = (
            text_bert[
                :, 1, :
            ].long()
        )

        token_type_ids = (
            text_bert[
                :, 2, :
            ].long()
        )

        bert_out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        ht = self.text_proj(
            bert_out.last_hidden_state[
                :, 0, :
            ]
        )

        ha = self.audio_encoder(
            audio,
            audio_lengths
        )

        hv = self.vision_encoder(
            vision,
            vision_lengths
        )

        text_score = (
            self.text_head(
                ht
            ).squeeze(
                -1
            )
        )

        delta = (
            self.fusion(
                torch.cat(
                    [
                        ht,
                        ha,
                        hv
                    ],
                    dim=-1
                )
            )
            .squeeze(
                -1
            )
        )

        hc = self.encode_context(
            context_text_bert,
            context_mask
        )

        context_delta = (
            self.context_fusion(
                torch.cat(
                    [
                        ht,
                        hc
                    ],
                    dim=-1
                )
            )
            .squeeze(
                -1
            )
        )

        has_context = (
            context_mask
            .sum(
                dim=1
            ) > 0
        ).float()

        return (
            text_score
            + self.delta_scale
            * delta
            + self.context_scale
            * context_delta
            * has_context
        )
