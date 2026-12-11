"""Modelo LSTM bidireccional + atención, multi-target multi-horizonte."""
from __future__ import annotations

import torch
from torch import nn


class TemporalAttention(nn.Module):
    """Atención aditiva (Bahdanau) sobre la salida temporal del LSTM."""

    def __init__(self, hidden: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
        # lstm_out: (B, T, H)
        attn_logits = self.score(lstm_out).squeeze(-1)  # (B, T)
        attn_weights = torch.softmax(attn_logits, dim=1).unsqueeze(-1)  # (B, T, 1)
        context = (lstm_out * attn_weights).sum(dim=1)  # (B, H)
        return context


class TrafficLSTM(nn.Module):
    def __init__(
        self,
        n_features: int,
        n_lanes: int,
        embed_dim: int = 8,
        hidden: int = 192,
        n_layers: int = 2,
        dropout: float = 0.25,
        n_horizons: int = 3,
        n_targets: int = 2,
        bidirectional: bool = True,
        use_attention: bool = True,
        use_lane_embedding: bool = True,
    ):
        super().__init__()
        self.n_horizons = n_horizons
        self.n_targets = n_targets
        self.bidirectional = bidirectional
        self.use_attention = use_attention
        self.use_lane_embedding = use_lane_embedding

        self.lane_emb = nn.Embedding(n_lanes, embed_dim) if use_lane_embedding else None
        lstm_input = n_features + (embed_dim if use_lane_embedding else 0)

        self.lstm = nn.LSTM(
            input_size=lstm_input,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        out_h = hidden * (2 if bidirectional else 1)
        self.attention = TemporalAttention(out_h) if use_attention else None

        # Ablation: sin atención la cabeza solo recibe el último hidden state
        # (no hay contexto ponderado que concatenar).
        head_in = out_h * 2 if use_attention else out_h
        self.head = nn.Sequential(
            nn.Linear(head_in, out_h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_h, out_h // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_h // 2, n_horizons * n_targets),
        )

    def forward(self, x: torch.Tensor, lane_ids: torch.Tensor) -> torch.Tensor:
        if self.use_lane_embedding:
            emb = self.lane_emb(lane_ids).unsqueeze(1).expand(-1, x.size(1), -1)
            lstm_in = torch.cat([x, emb], dim=-1)
        else:
            lstm_in = x
        out, _ = self.lstm(lstm_in)
        last = out[:, -1, :]
        if self.use_attention:
            context = self.attention(out)
            fused = torch.cat([context, last], dim=-1)
        else:
            fused = last
        return self.head(fused).view(-1, self.n_horizons, self.n_targets)
