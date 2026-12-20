"""Part 1 Video-Only Models (Dual-Stream: RGB + Adjacent Temporal Stream)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from torchvision.models import ResNet18_Weights, ResNet50_Weights
from transformers import VivitModel


def compute_adjacent_temporal_stream(frames: torch.Tensor) -> torch.Tensor:
    """Computes adjacent frame differences x[t] - x[t-1] within the live window.

    Avoids t=0 baseline subtraction (frame[t] - frame[0]) for real-time streaming.
    frames: (B, T, C, H, W)
    """
    if frames.size(1) <= 1:
        return torch.zeros_like(frames)
    diffs = frames[:, 1:] - frames[:, :-1]
    pad = torch.zeros_like(frames[:, :1])
    return torch.cat([pad, diffs], dim=1)


class DualStreamResNet50(nn.Module):
    """Part 1 Model 1: resnet50 with Dual-Stream RGB + Temporal encoder."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        rgb_base = tv_models.resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        self.rgb_encoder = nn.Sequential(*list(rgb_base.children())[:-1])

        temp_base = tv_models.resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.temp_encoder = nn.Sequential(*list(temp_base.children())[:-1])

        feat_dim = rgb_base.fc.in_features + temp_base.fc.in_features  # 2048 + 512 = 2560
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def encode_features(self, frames: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = frames.shape
        temp_frames = compute_adjacent_temporal_stream(frames)

        rgb_f = self.rgb_encoder(frames.view(b * t, c, h, w)).view(b, t, -1).mean(dim=1)
        tmp_f = self.temp_encoder(temp_frames.view(b * t, c, h, w)).view(b, t, -1).mean(dim=1)
        return torch.cat([rgb_f, tmp_f], dim=-1)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode_features(frames))


class CompactTemporalConvGRU(nn.Module):
    """Memory-efficient temporal motion stream for DualStreamViViT on 6GB VRAM."""

    def __init__(self, out_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.gru = nn.GRU(128, out_dim // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, temp_frames: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = temp_frames.shape
        x = self.spatial(temp_frames.view(b * t, c, h, w)).view(b, t, -1)
        seq, _ = self.gru(x)
        return self.drop(self.norm(seq.mean(dim=1)))


class DualStreamViViT(nn.Module):
    """Part 1 Model 2: vivit (google/vivit-b-16x2-kinetics400) + Temporal stream."""

    def __init__(
        self,
        num_classes: int = 5,
        num_frames: int = 8,
        dropout: float = 0.3,
        use_grad_ckpt: bool = True,
    ):
        super().__init__()
        base = VivitModel.from_pretrained(
            "google/vivit-b-16x2-kinetics400",
            local_files_only=True,
            use_kernels=False,
            attn_implementation="sdpa",
        )
        if num_frames != base.config.num_frames:
            pe = base.embeddings.position_embeddings.data
            cls_pe = pe[:, :1, :]
            old_t = base.config.num_frames // base.config.tubelet_size[0]  # 16
            new_t = max(1, num_frames // base.config.tubelet_size[0])       # 4 for T=8
            spatial_tokens = (base.config.image_size // base.config.tubelet_size[1]) ** 2  # 196
            tok_pe = pe[:, 1:, :].reshape(1, old_t, spatial_tokens, base.config.hidden_size).permute(0, 3, 2, 1)
            tok_pe_new = F.interpolate(tok_pe, size=(spatial_tokens, new_t), mode="bilinear", align_corners=False)
            tok_pe_new = tok_pe_new.permute(0, 3, 2, 1).reshape(1, new_t * spatial_tokens, base.config.hidden_size)
            base.config.num_frames = num_frames
            base.embeddings.position_embeddings = nn.Parameter(torch.cat([cls_pe, tok_pe_new], dim=1))

        if use_grad_ckpt:
            base.gradient_checkpointing_enable()

        self.rgb_vivit = base
        self.temp_stream = CompactTemporalConvGRU(out_dim=256, dropout=dropout)

        feat_dim = base.config.hidden_size + 256  # 768 + 256 = 1024
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def encode_features(self, frames: torch.Tensor) -> torch.Tensor:
        temp_frames = compute_adjacent_temporal_stream(frames)
        rgb_out = self.rgb_vivit(pixel_values=frames).last_hidden_state[:, 0, :]
        tmp_out = self.temp_stream(temp_frames)
        return torch.cat([rgb_out, tmp_out], dim=-1)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode_features(frames))


class DualStreamCNNLSTM(nn.Module):
    """Part 1 Model 3: CNNLSTM with Dual-Stream RGB + Temporal BiLSTM branches."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        rgb_base = tv_models.resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.rgb_cnn = nn.Sequential(*list(rgb_base.children())[:-1])
        self.rgb_lstm = nn.LSTM(
            input_size=rgb_base.fc.in_features,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        tmp_base = tv_models.resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.tmp_cnn = nn.Sequential(*list(tmp_base.children())[:-1])
        self.tmp_lstm = nn.LSTM(
            input_size=tmp_base.fc.in_features,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        feat_dim = 512 + 256  # 768
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def encode_features(self, frames: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = frames.shape
        temp_frames = compute_adjacent_temporal_stream(frames)

        rgb_seq = self.rgb_cnn(frames.view(b * t, c, h, w)).view(b, t, -1)
        rgb_out, _ = self.rgb_lstm(rgb_seq)
        rgb_feat = rgb_out.mean(dim=1)

        tmp_seq = self.tmp_cnn(temp_frames.view(b * t, c, h, w)).view(b, t, -1)
        tmp_out, _ = self.tmp_lstm(tmp_seq)
        tmp_feat = tmp_out.mean(dim=1)
        return torch.cat([rgb_feat, tmp_feat], dim=-1)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode_features(frames))
