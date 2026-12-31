import torch
import torch.nn as nn

from models.bert_tav_regression import BertTAVRegression


class BertTAVSingleContextRegression(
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

        self.context_head = nn.Sequential(
            nn.Linear(
                text_out * 4 + 2,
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
                128
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                128,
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

        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        return self.text_proj(
            out.last_hidden_state[
                :, 0, :
            ]
        )

    def encode_context(
        self,
        text_bert,
        context_mask
    ):
        batch_size = text_bert.size(
            0
        )

        valid = context_mask > 0

        result = torch.zeros(
            batch_size,
            256,
            device=text_bert.device
        )

        if valid.any():
            result[
                valid
            ] = self.encode_text(
                text_bert[
                    valid
                ]
            )

        return result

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
        context_distance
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

        hc = self.encode_context(
            context_text_bert,
            context_mask
        )

        similarity = (
            context_similarity
            .unsqueeze(
                -1
            )
        )

        distance = torch.log1p(
            context_distance
        ).unsqueeze(
            -1
        )

        context_features = torch.cat(
            [
                ht,
                hc,
                ht * hc,
                torch.abs(
                    ht - hc
                ),
                similarity,
                distance
            ],
            dim=-1
        )

        context_delta = self.context_head(
            context_features
        ).squeeze(
            -1
        )

        return (
            text_score
            + self.delta_scale
            * multimodal_delta
            + self.context_scale
            * context_delta
            * context_mask
        )
