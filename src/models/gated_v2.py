"""v2 Gated Multimodal Fusion + Engineered 512 Hz Physiological Features + CORAL Ordinal Head."""
from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
import torchvision.models.video as video_models
from torchvision.models import ResNet18_Weights
from torchvision.models.video import R2Plus1D_18_Weights, Swin3D_T_Weights

from src.models.part2_models import to_kinetics_video_tensor
from src.models.sensory_1dcnn import EmotionFeatureEncoder, Sensory3x1DCNN


def extract_bio_stats_torch(bio: torch.Tensor) -> torch.Tensor:
    """Extracts 18 engineered GSR/ECG/EMG summary features directly from (B, 3, L) on GPU.

    Channels: 0=GSR (tonic/phasic proxies), 1=ECG (energy/HRV proxies), 2=EMG (RMS/ZCR proxies).
    """
    b, _, length = bio.shape
    eps = 1e-6
    t_lin = torch.linspace(-1.0, 1.0, length, device=bio.device, dtype=bio.dtype)
    t_norm = float((t_lin ** 2).sum().item()) + eps

    def _chan_feats(x: torch.Tensor, is_gsr: bool = False, is_ecg: bool = False) -> torch.Tensor:
        mean = x.mean(dim=-1)
        xc = x - mean.unsqueeze(-1)
        std = torch.sqrt((xc ** 2).mean(dim=-1) + eps)
        rms = torch.sqrt((x ** 2).mean(dim=-1) + eps)
        dx = x[:, 1:] - x[:, :-1]
        abs_dx_mean = dx.abs().mean(dim=-1)
        if is_gsr:
            slope = (xc * t_lin.unsqueeze(0)).sum(dim=-1) / t_norm
            rng = x.max(dim=-1).values - x.min(dim=-1).values
            pos_frac = (dx > 0).to(x.dtype).mean(dim=-1)
            return torch.stack([mean, std, slope, rng, abs_dx_mean, pos_frac], dim=-1)
        if is_ecg:
            rmssd_proxy = torch.sqrt((dx ** 2).mean(dim=-1) + eps)
            peak_abs = x.abs().amax(dim=-1)
            z = xc / (std.unsqueeze(-1) + eps)
            skew_proxy = torch.clamp((z ** 3).mean(dim=-1), -5.0, 5.0)
            return torch.stack([mean, std, rms, rmssd_proxy, peak_abs, skew_proxy], dim=-1)
        # EMG
        mean_abs = x.abs().mean(dim=-1)
        p95_proxy = torch.quantile(x.float().abs(), 0.95, dim=-1).to(x.dtype)
        zcr = ((x[:, 1:] * x[:, :-1]) < 0).to(x.dtype).mean(dim=-1)
        return torch.stack([mean, std, rms, mean_abs, p95_proxy, zcr], dim=-1)

    gsr_f = _chan_feats(bio[:, 0, :], is_gsr=True)
    ecg_f = _chan_feats(bio[:, 1, :], is_ecg=True)
    emg_f = _chan_feats(bio[:, 2, :])
    return torch.cat([gsr_f, ecg_f, emg_f], dim=-1)  # (B, 18)


class ModalityReliabilityGate(nn.Module):
    """Learns per-sample reliability weights over [video, emotion, sensory] embeddings."""

    def __init__(self, vis_dim: int, emo_dim: int, bio_dim: int, hidden: int = 128, dropout: float = 0.35):
        super().__init__()
        self.vis_proj = nn.Sequential(nn.LayerNorm(vis_dim), nn.Linear(vis_dim, 256), nn.GELU(), nn.Dropout(dropout))
        self.emo_proj = nn.Sequential(nn.LayerNorm(emo_dim), nn.Linear(emo_dim, 256), nn.GELU(), nn.Dropout(dropout))
        self.bio_proj = nn.Sequential(nn.LayerNorm(bio_dim), nn.Linear(bio_dim, 256), nn.GELU(), nn.Dropout(dropout))
        self.gate = nn.Sequential(
            nn.LayerNorm(256 * 3),
            nn.Linear(256 * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 3),
        )

    def forward(self, z_vis: torch.Tensor, z_emo: torch.Tensor, z_bio: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pv = self.vis_proj(z_vis)
        pe = self.emo_proj(z_emo)
        pb = self.bio_proj(z_bio)
        cat = torch.cat([pv, pe, pb], dim=-1)
        # Softmax weights centered near 1.0 via 3 * softmax so scale stays stable
        alpha = torch.softmax(self.gate(cat), dim=-1)  # (B, 3)
        scaled = torch.cat([
            (3.0 * alpha[:, 0:1]) * pv,
            (3.0 * alpha[:, 1:2]) * pe,
            (3.0 * alpha[:, 2:3]) * pb,
        ], dim=-1)
        return scaled, alpha


class OrdinalPainLoss(nn.Module):
    """CE(label_smoothing) + Expected-Pain MSE + CORAL cumulative binary ordinal BCE."""

    def __init__(self, label_smoothing: float = 0.05, mse_weight: float = 0.5, coral_weight: float = 0.3):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.mse_weight = mse_weight
        self.coral_weight = coral_weight
        self.register_buffer("levels", torch.arange(5, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, ordinal_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_ce = self.ce(logits, targets)
        probs = F.softmax(logits.float(), dim=-1)
        expected = (probs * self.levels.to(probs.device)).sum(dim=-1)
        loss_mse = F.mse_loss(expected, targets.float())

        # CORAL targets: y > k for k in {0, 1, 2, 3}
        thresholds = torch.arange(4, device=targets.device).unsqueeze(0)
        coral_t = (targets.unsqueeze(1) > thresholds).float()
        loss_coral = F.binary_cross_entropy_with_logits(ordinal_logits.float(), coral_t)
        return loss_ce + self.mse_weight * loss_mse + self.coral_weight * loss_coral


class GatedOrdinalMultimodal(nn.Module):
    """Unified v2 architecture: visual backbone + HSEmotion + 3x1D-CNN + 18-d bio stats + gated fusion + CORAL head."""

    def __init__(self, backbone_type: str = "Multimodal_CNN", num_classes: int = 5, dropout: float = 0.35, pretrained: bool = True):
        super().__init__()
        self.backbone_type = backbone_type
        if backbone_type == "Multimodal_CNN":
            base = tv_models.resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
            self.video_backbone = nn.Sequential(*list(base.children())[:-1])
            vis_dim = base.fc.in_features  # 512
        elif backbone_type == "3D_CNN":
            base = video_models.r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None)
            vis_dim = base.fc.in_features  # 512
            base.fc = nn.Identity()
            self.video_backbone = base
        elif backbone_type == "videoSwin":
            base = video_models.swin3d_t(weights=Swin3D_T_Weights.KINETICS400_V1 if pretrained else None)
            vis_dim = base.head.in_features  # 768
            base.head = nn.Identity()
            self.video_backbone = base
        else:
            raise ValueError(f"Unsupported backbone_type: {backbone_type}")

        self.emotion_encoder = EmotionFeatureEncoder(in_dim=1290, out_dim=256, dropout=dropout)
        self.sensory_encoder = Sensory3x1DCNN(per_channel_dim=64, dropout=min(0.4, dropout))
        self.bio_stats_proj = nn.Sequential(
            nn.LayerNorm(18),
            nn.Linear(18, 64),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        bio_dim = self.sensory_encoder.out_dim + 64  # 192 + 64 = 256
        emo_dim = self.emotion_encoder.out_dim       # 256

        self.fusion_gate = ModalityReliabilityGate(vis_dim=vis_dim, emo_dim=emo_dim, bio_dim=bio_dim, dropout=dropout)
        self.cls_head = nn.Sequential(
            nn.LayerNorm(256 * 3),
            nn.Dropout(dropout),
            nn.Linear(256 * 3, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
        # CORAL ordinal auxiliary head (4 cumulative binary thresholds: >0, >1, >2, >3)
        self.ordinal_head = nn.Sequential(
            nn.LayerNorm(256 * 3),
            nn.Dropout(dropout),
            nn.Linear(256 * 3, 128),
            nn.GELU(),
            nn.Linear(128, 4),
        )
        # Auxiliary unimodal heads to preserve representation quality under modality dropout
        self.bio_aux_head = nn.Sequential(nn.LayerNorm(bio_dim), nn.Dropout(dropout), nn.Linear(bio_dim, num_classes))
        self.emo_aux_head = nn.Sequential(nn.LayerNorm(emo_dim), nn.Dropout(dropout), nn.Linear(emo_dim, num_classes))

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.video_backbone.parameters():
            p.requires_grad = trainable

    def encode_video(self, frames: torch.Tensor) -> torch.Tensor:
        if self.backbone_type == "Multimodal_CNN":
            b, t, c, h, w = frames.shape
            return self.video_backbone(frames.view(b * t, c, h, w)).view(b, t, -1).mean(dim=1)
        if self.backbone_type == "3D_CNN":
            return self.video_backbone(to_kinetics_video_tensor(frames, target_hw=112))
        return self.video_backbone(to_kinetics_video_tensor(frames, target_hw=224))

    def forward(
        self,
        frames: torch.Tensor,
        f_emotion: torch.Tensor,
        bio: torch.Tensor,
        modality_dropout: float = 0.0,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        z_vis = self.encode_video(frames)
        z_emo = self.emotion_encoder(f_emotion)
        z_bio_wave = self.sensory_encoder(bio)
        z_bio_stat = self.bio_stats_proj(extract_bio_stats_torch(bio))
        z_bio = torch.cat([z_bio_wave, z_bio_stat], dim=-1)

        if self.training and modality_dropout > 0.0:
            bsz = z_vis.size(0)
            drop_vis = (torch.rand(bsz, 1, device=z_vis.device) < modality_dropout).to(z_vis.dtype)
            drop_bio = (torch.rand(bsz, 1, device=z_bio.device) < modality_dropout).to(z_bio.dtype)
            # Never drop both visual and bio simultaneously on the same sample
            both = (drop_vis > 0.5) & (drop_bio > 0.5)
            drop_bio = torch.where(both, torch.zeros_like(drop_bio), drop_bio)
            z_vis_f = z_vis * (1.0 - drop_vis)
            z_bio_f = z_bio * (1.0 - drop_bio)
        else:
            z_vis_f, z_bio_f = z_vis, z_bio

        fused, gates = self.fusion_gate(z_vis_f, z_emo, z_bio_f)
        logits = self.cls_head(fused)
        if not return_aux:
            return logits
        return {
            "logits": logits,
            "ordinal_logits": self.ordinal_head(fused),
            "bio_logits": self.bio_aux_head(z_bio),
            "emo_logits": self.emo_aux_head(z_emo),
            "gates": gates,
        }
