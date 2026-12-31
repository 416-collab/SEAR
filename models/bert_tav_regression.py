import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from transformers import AutoModel


class SequenceEncoder(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        out_dim,
        dropout
    ):
        super().__init__()

        self.rnn = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.out = nn.Sequential(
            nn.Linear(hidden_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, x, lengths):
        lengths = lengths.clamp(
            min=1,
            max=x.size(1)
        )

        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (h, _) = self.rnn(packed)

        h = torch.cat(
            [h[-2], h[-1]],
            dim=-1
        )

        return self.out(h)


class BertTAVRegression(nn.Module):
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
        super().__init__()

        self.bert = AutoModel.from_pretrained(
            bert_path,
            local_files_only=True
        )

        self.text_proj = nn.Sequential(
            nn.Linear(768, text_out),
            nn.LayerNorm(text_out),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.audio_encoder = SequenceEncoder(
            audio_dim,
            av_hidden,
            av_out,
            dropout
        )

        self.vision_encoder = SequenceEncoder(
            vision_dim,
            av_hidden,
            av_out,
            dropout
        )

        self.text_head = nn.Sequential(
            nn.Linear(text_out, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

        self.fusion = nn.Sequential(
            nn.Linear(
                text_out + av_out + av_out,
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

        self.delta_scale = nn.Parameter(
            torch.tensor(0.1)
        )

    def forward(
        self,
        text_bert,
        audio,
        vision,
        audio_lengths,
        vision_lengths
    ):
        input_ids = text_bert[:, 0, :].long()
        attention_mask = text_bert[:, 1, :].long()
        token_type_ids = text_bert[:, 2, :].long()

        bert_out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        ht = self.text_proj(
            bert_out.last_hidden_state[:, 0, :]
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

        return text_score + self.delta_scale * delta
