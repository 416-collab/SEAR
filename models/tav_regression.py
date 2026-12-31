import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class SequenceEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.rnn = nn.GRU(
            hidden_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, lengths):
        x = self.proj(x)
        lengths = lengths.clamp(min=1, max=x.size(1))
        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )
        _, h = self.rnn(packed)
        h = torch.cat([h[-2], h[-1]], dim=-1)
        return self.dropout(h)


class TAVRegressionBaseline(nn.Module):
    def __init__(
        self,
        text_dim,
        audio_dim,
        vision_dim,
        hidden_dim=128,
        fusion_dim=256,
        dropout=0.2,
        mode="tav"
    ):
        super().__init__()

        self.mode = mode

        self.text_encoder = SequenceEncoder(
            text_dim,
            hidden_dim,
            dropout
        )

        self.audio_encoder = SequenceEncoder(
            audio_dim,
            hidden_dim,
            dropout
        )

        self.vision_encoder = SequenceEncoder(
            vision_dim,
            hidden_dim,
            dropout
        )

        dims = {
            "t": hidden_dim * 2,
            "a": hidden_dim * 2,
            "v": hidden_dim * 2,
            "ta": hidden_dim * 4,
            "tv": hidden_dim * 4,
            "av": hidden_dim * 4,
            "tav": hidden_dim * 6
        }

        self.head = nn.Sequential(
            nn.Linear(dims[mode], fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 1)
        )

    def forward(
        self,
        text,
        audio,
        vision,
        text_lengths,
        audio_lengths,
        vision_lengths
    ):
        features = []

        if "t" in self.mode:
            features.append(
                self.text_encoder(text, text_lengths)
            )

        if "a" in self.mode:
            features.append(
                self.audio_encoder(audio, audio_lengths)
            )

        if "v" in self.mode:
            features.append(
                self.vision_encoder(vision, vision_lengths)
            )

        h = torch.cat(features, dim=-1)

        return self.head(h).squeeze(-1)
