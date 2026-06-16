from __future__ import annotations

import math
import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, L, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class ResidualConvBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7, stride: int = 2, dropout: float = 0.1):
        super().__init__()
        padding = kernel_size // 2

        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size,
            stride=stride, padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm1d(channels)
        self.act = nn.GELU()

        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size,
            stride=1, padding=padding, bias=False
        )
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

        if stride != 1:
            self.proj = nn.Sequential(
                nn.AvgPool1d(kernel_size=stride, stride=stride),
                nn.Conv1d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(channels),
            )
        else:
            self.proj = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.proj(x)
        x = self.act(self.bn1(self.conv1(x)))
        x = self.drop(x)
        x = self.bn2(self.conv2(x))
        x = self.act(x + identity)
        return x


class FeedForwardBlock(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 2.0, dropout: float = 0.1):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForwardBlock(dim, mlp_ratio=2.0, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm1(x)
        z, _ = self.attn(z, z, z, need_weights=False)
        x = x + z
        x = self.ffn(self.norm2(x))
        return x


class ECGDANBackbone(nn.Module):
    """
    Input:
      - ecg only: Tensor[B, 12, T]
      - ecg + features: tuple(ecg, age_sex)

    Output:
      - embedding Tensor[B, num_classes]

    This is designed to be plugged into create_ecg_model(..., n_classes=128)
    so the Lightning module can keep using the same binary/survival heads.
    """

    def __init__(
        self,
        input_channels: int = 12,
        num_classes: int = 128,
        seq_length: int = 4096,
        num_features: int = 0,
        conv_channels: int = 64,
        num_res_blocks: int = 4,
        kernel_size: int = 7,
        lead_attn_heads: int = 4,
        temporal_attn_heads: int = 4,
        dropout: float = 0.1,
        temporal_shared: bool = False,
        **kwargs,
    ):
        super().__init__()

        self.input_channels = input_channels
        self.num_classes = num_classes
        self.seq_length = seq_length
        self.num_features = num_features
        self.conv_channels = conv_channels
        self.num_res_blocks = num_res_blocks
        self.temporal_shared = temporal_shared

        # Shared lead-wise encoder
        self.lead_stem = nn.Sequential(
            nn.Conv1d(1, conv_channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(conv_channels),
            nn.GELU(),
        )

        self.lead_encoder = nn.Sequential(*[
            ResidualConvBlock1D(
                channels=conv_channels,
                kernel_size=kernel_size,
                stride=2,
                dropout=dropout,
            )
            for _ in range(num_res_blocks)
        ])

        reduced_len = max(1, seq_length // (2 ** num_res_blocks))
        self.reduced_len = reduced_len

        # Keep lead-token dimension small.
        self.lead_token_dim = 256

        # Compress each lead to a compact token before cross-lead attention.
        self.lead_pool = nn.AdaptiveAvgPool1d(1)
        self.lead_proj = nn.Linear(conv_channels, self.lead_token_dim)

        # Lead attention: 12 compact lead tokens
        self.lead_pos = SinusoidalPositionalEncoding(self.lead_token_dim, max_len=input_channels)
        self.lead_block = SelfAttentionBlock(
            dim=self.lead_token_dim,
            num_heads=lead_attn_heads,
            dropout=dropout,
        )

        # Temporal attention: sequence inside each lead
        self.temporal_pos = SinusoidalPositionalEncoding(conv_channels, max_len=reduced_len)
        if temporal_shared:
            self.temporal_block = SelfAttentionBlock(
                dim=conv_channels,
                num_heads=temporal_attn_heads,
                dropout=dropout,
            )
        else:
            self.temporal_blocks = nn.ModuleList([
                SelfAttentionBlock(
                    dim=conv_channels,
                    num_heads=temporal_attn_heads,
                    dropout=dropout,
                )
                for _ in range(input_channels)
            ])

        pooled_ecg_dim = 2 * input_channels * conv_channels  # max + avg pool
        hidden_dim = max(128, num_classes)

        self.ecg_proj = nn.Sequential(
            nn.Linear(pooled_ecg_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if num_features > 0:
            self.feature_proj_dim = 5 * num_features
            self.feature_proj = nn.Linear(num_features, self.feature_proj_dim)
            self.out_proj = nn.Linear(hidden_dim + self.feature_proj_dim, num_classes)
        else:
            self.feature_proj = None
            self.out_proj = nn.Linear(hidden_dim, num_classes)

    def _encode_ecg(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 12, T)
        b, leads, t = x.shape
        if leads != self.input_channels:
            raise ValueError(f"Expected {self.input_channels} leads, got {leads}")

        # Shared per-lead CNN
        x = x.reshape(b * leads, 1, t)
        x = self.lead_stem(x)
        x = self.lead_encoder(x)  # (B*12, C, L)

        _, c, l = x.shape
        x = x.reshape(b, leads, c, l)  # (B, 12, C, L)

        # Lead attention: compress each lead to a compact token first
        lead_tokens = x.reshape(b * leads, c, l)                # (B*12, C, L)
        lead_tokens = self.lead_pool(lead_tokens).squeeze(-1)   # (B*12, C)
        lead_tokens = self.lead_proj(lead_tokens)               # (B*12, D)
        lead_tokens = lead_tokens.reshape(b, leads, self.lead_token_dim)  # (B, 12, D)

        lead_tokens = self.lead_pos(lead_tokens)
        lead_tokens = self.lead_block(lead_tokens)              # (B, 12, D)

        # Turn lead-attention output into lightweight per-lead gates
        lead_gates = torch.sigmoid(lead_tokens.mean(dim=-1, keepdim=True))  # (B, 12, 1)
        h_la = x * lead_gates.unsqueeze(-1)                                  # (B, 12, C, L)

        # Temporal attention inside each lead
        temporal_out = []
        for i in range(leads):
            seq_i = x[:, i].transpose(1, 2)  # (B, L, C)
            seq_i = self.temporal_pos(seq_i)
            if self.temporal_shared:
                seq_i = self.temporal_block(seq_i)
            else:
                seq_i = self.temporal_blocks[i](seq_i)
            temporal_out.append(seq_i.transpose(1, 2))  # (B, C, L)

        h_ta = torch.stack(temporal_out, dim=1)  # (B, 12, C, L)

        # Combine branches
        h = h_la + h_ta

        max_pool = h.amax(dim=-1)   # (B, 12, C)
        avg_pool = h.mean(dim=-1)   # (B, 12, C)
        pooled = torch.cat([max_pool, avg_pool], dim=-1).reshape(b, -1)

        return self.ecg_proj(pooled)

    def forward(self, input_tensor):
        if self.num_features > 0:
            ecg, age_sex = input_tensor
        else:
            ecg = input_tensor
            age_sex = None

        ecg = torch.nan_to_num(ecg)
        z = self._encode_ecg(ecg)

        if self.feature_proj is not None and age_sex is not None:
            age_sex = self.feature_proj(age_sex)
            z = torch.cat([z, age_sex], dim=1)

        return self.out_proj(z)