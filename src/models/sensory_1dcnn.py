"""Shared 3x1D-CNN physiological sensory branch and affect feature encoder."""
import torch
import torch.nn as nn


class Channel1DCNN(nn.Module):
    """Single-channel 1D-CNN for 512 Hz physiological waveforms (GSR, ECG, or EMG)."""

    def __init__(self, out_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=4, stride=4),
            nn.Conv1d(32, 64, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=4, stride=4),
            nn.Conv1d(64, out_dim, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L)
        return self.drop(self.net(x).squeeze(-1))


class Sensory3x1DCNN(nn.Module):
    """Three independent 1D-CNNs for GSR, ECG, and EMG channels -> 192-d embedding."""

    def __init__(self, per_channel_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.gsr_enc = Channel1DCNN(out_dim=per_channel_dim, dropout=dropout)
        self.ecg_enc = Channel1DCNN(out_dim=per_channel_dim, dropout=dropout)
        self.emg_enc = Channel1DCNN(out_dim=per_channel_dim, dropout=dropout)
        self.out_dim = per_channel_dim * 3

    def forward(self, bio: torch.Tensor) -> torch.Tensor:
        # bio: (B, 3, L) -> [GSR, ECG, EMG]
        z_gsr = self.gsr_enc(bio[:, 0:1, :])
        z_ecg = self.ecg_enc(bio[:, 1:2, :])
        z_emg = self.emg_enc(bio[:, 2:3, :])
        return torch.cat([z_gsr, z_ecg, z_emg], dim=-1)


class EmotionFeatureEncoder(nn.Module):
    """Temporal encoder over aligned per-frame facial emotion/affect features f_emotion."""

    def __init__(self, in_dim: int = 1290, out_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.temporal = nn.GRU(
            input_size=256,
            hidden_size=out_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.norm = nn.LayerNorm(out_dim)
        self.out_dim = out_dim

    def forward(self, f_emotion: torch.Tensor) -> torch.Tensor:
        # f_emotion: (B, T, 1290)
        h = self.proj(f_emotion)
        seq_out, _ = self.temporal(h)
        # Mean + final-token pooling preserves both tonic and peak affect cues
        pooled = 0.5 * (seq_out.mean(dim=1) + seq_out[:, -1, :])
        return self.norm(pooled)
