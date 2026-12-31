import torch
import torch.nn as nn

from models.bert_tav_regression import BertTAVRegression


class BertTAVContextGateV2Regression(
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

        self.semantic_score = nn.Sequential(
            nn.Linear(
                text_out * 4 + 4,
                256
            ),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

        self.retrieval_prior = nn.Sequential(
            nn.Linear(3, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

        self.null_score = nn.Sequential(
            nn.Linear(text_out, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

        self.context_fusion = nn.Sequential(
            nn.Linear(
                text_out * 4,
                fusion_dim
            ),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

        self.context_scale = nn.Parameter(
            torch.tensor(0.05)
        )

        self.log_temperature = nn.Parameter(
            torch.tensor(0.0)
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
            device=flat.device,
            dtype=torch.float32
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

        hc = self.encode_contexts(
            context_text_bert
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

        multimodal_delta = self.fusion(
            torch.cat(
                [
                    ht,
                    ha,
                    hv
                ],
                dim=-1
            )
        ).squeeze(-1)

        b, k, d = hc.shape

        target = ht.unsqueeze(1).expand(
            -1,
            k,
            -1
        )

        target_sentiment = (
            self.text_head(ht)
            .unsqueeze(1)
            .expand(-1, k, -1)
        )

        context_sentiment = (
            self.text_head(
                hc.reshape(
                    b * k,
                    d
                )
            )
            .reshape(
                b,
                k,
                1
            )
        )

        sentiment_difference = torch.abs(
            target_sentiment
            - context_sentiment
        )

        sentiment_product = (
            target_sentiment
            * context_sentiment
        )

        semantic_features = torch.cat(
            [
                target,
                hc,
                target * hc,
                torch.abs(
                    target - hc
                ),
                target_sentiment,
                context_sentiment,
                sentiment_difference,
                sentiment_product
            ],
            dim=-1
        )

        semantic_logits = (
            self.semantic_score(
                semantic_features
            )
            .squeeze(-1)
        )

        recency = torch.where(
            context_distance > 0,
            1.0 / (
                1.0
                + context_distance
            ),
            torch.zeros_like(
                context_distance
            )
        )

        reciprocal_rank = torch.where(
            context_rank > 0,
            1.0 / context_rank,
            torch.zeros_like(
                context_rank
            )
        )

        prior_features = torch.stack(
            [
                context_similarity,
                recency,
                reciprocal_rank
            ],
            dim=-1
        )

        prior_logits = (
            self.retrieval_prior(
                prior_features
            )
            .squeeze(-1)
        )

        context_logits = (
            semantic_logits
            + prior_logits
        )

        context_logits = (
            context_logits.masked_fill(
                context_mask <= 0,
                -1e4
            )
        )

        null_logit = self.null_score(
            ht
        )

        logits = torch.cat(
            [
                context_logits,
                null_logit
            ],
            dim=1
        )

        temperature = (
            self.log_temperature
            .exp()
            .clamp(
                0.5,
                2.0
            )
        )

        probabilities = torch.softmax(
            logits / temperature,
            dim=1
        )

        context_probabilities = (
            probabilities[:, :k]
            * context_mask
        )

        null_probability = (
            probabilities[:, k]
        )

        validity = (
            1.0
            - null_probability
        )

        context_vector = (
            hc
            * context_probabilities.unsqueeze(
                -1
            )
        ).sum(
            dim=1
        )

        context_features = torch.cat(
            [
                ht,
                context_vector,
                ht * context_vector,
                torch.abs(
                    ht - context_vector
                )
            ],
            dim=-1
        )

        context_delta = (
            self.context_fusion(
                context_features
            )
            .squeeze(-1)
        )

        output = (
            text_score
            + self.delta_scale
            * multimodal_delta
            + self.context_scale
            * validity
            * context_delta
        )

        conditional_weights = (
            context_probabilities
            / (
                context_probabilities.sum(
                    dim=1,
                    keepdim=True
                )
                + 1e-8
            )
        )

        if return_gates:
            return (
                output,
                context_probabilities,
                conditional_weights
            )

        return output
