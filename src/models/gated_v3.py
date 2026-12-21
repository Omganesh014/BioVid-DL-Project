"""v3 Architecture: Subject-Baseline Bio + Real Pain AUs (AU4/6/7/9/10/43) + 4-Way Gate + Pairwise Subject Ranking Loss."""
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


class PainAUEncoder(nn.Module):
    """Encodes real MediaPipe Pain AU sequence (AU4/6/7/9/10/43, 12-d) + 36-d dynamics."""

    def __init__(self, au_seq_dim: int = 12, au_stat_dim: int = 36, out_dim: int = 192, dropout: float = 0.35):
        super().__init__()
        self.seq_proj = nn.Sequential(nn.LayerNorm(au_seq_dim), nn.Linear(au_seq_dim, 64), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(input_size=64, hidden_size=64, num_layers=1, batch_first=True, bidirectional=True)
        self.stat_proj = nn.Sequential(nn.LayerNorm(au_stat_dim), nn.Linear(au_stat_dim, 64), nn.GELU(), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(128 + 64)
        self.out_dim = out_dim  # 192

    def forward(self, au_seq: torch.Tensor, au_stats: torch.Tensor) -> torch.Tensor:
        h = self.seq_proj(au_seq)
        seq_out, _ = self.gru(h)
        pooled = 0.5 * (seq_out.mean(dim=1) + seq_out.amax(dim=1))
        st = self.stat_proj(au_stats)
        return self.norm(torch.cat([pooled, st], dim=-1))


class ModalityReliabilityGate4(nn.Module):
    """4-way learned reliability gate over [video, emotion, pain_AUs, subject_baseline_bio]."""

    def __init__(self, vis_dim: int, emo_dim: int, au_dim: int, bio_dim: int, proj_dim: int = 192, dropout: float = 0.35):
        super().__init__()
        self.vis_proj = nn.Sequential(nn.LayerNorm(vis_dim), nn.Linear(vis_dim, proj_dim), nn.GELU(), nn.Dropout(dropout))
        self.emo_proj = nn.Sequential(nn.LayerNorm(emo_dim), nn.Linear(emo_dim, proj_dim), nn.GELU(), nn.Dropout(dropout))
        self.au_proj = nn.Sequential(nn.LayerNorm(au_dim), nn.Linear(au_dim, proj_dim), nn.GELU(), nn.Dropout(dropout))
        self.bio_proj = nn.Sequential(nn.LayerNorm(bio_dim), nn.Linear(bio_dim, proj_dim), nn.GELU(), nn.Dropout(dropout))
        self.gate = nn.Sequential(
            nn.LayerNorm(proj_dim * 4),
            nn.Linear(proj_dim * 4, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 4),
        )
        self.out_dim = proj_dim * 4

    def forward(
        self, z_vis: torch.Tensor, z_emo: torch.Tensor, z_au: torch.Tensor, z_bio: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pv = self.vis_proj(z_vis)
        pe = self.emo_proj(z_emo)
        pa = self.au_proj(z_au)
        pb = self.bio_proj(z_bio)
        alpha = torch.softmax(self.gate(torch.cat([pv, pe, pa, pb], dim=-1)), dim=-1)  # (B, 4)
        scaled = torch.cat([
            (4.0 * alpha[:, 0:1]) * pv,
            (4.0 * alpha[:, 1:2]) * pe,
            (4.0 * alpha[:, 2:3]) * pa,
            (4.0 * alpha[:, 3:4]) * pb,
        ], dim=-1)
        return scaled, alpha


class SubjectPairwiseRankingLossV3(nn.Module):
    """CE(ls) + Expected-Pain MSE + CORAL + Within-Subject Pairwise Ranking Loss (PA4>PA3>PA2>PA1>BL1)."""

    def __init__(
        self,
        label_smoothing: float = 0.05,
        mse_weight: float = 0.5,
        coral_weight: float = 0.3,
        rank_weight: float = 0.6,
        margin_per_level: float = 0.4,
    ):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.mse_weight = mse_weight
        self.coral_weight = coral_weight
        self.rank_weight = rank_weight
        self.margin_per_level = margin_per_level
        self.register_buffer("levels", torch.arange(5, dtype=torch.float32))

    def forward(
        self,
        logits: torch.Tensor,
        ordinal_logits: torch.Tensor,
        targets: torch.Tensor,
        subj_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        loss_ce = self.ce(logits, targets)
        probs = F.softmax(logits.float(), dim=-1)
        expected = (probs * self.levels.to(probs.device)).sum(dim=-1)
        loss_mse = F.mse_loss(expected, targets.float())

        # CORAL cumulative binary BCE: y > 0, >1, >2, >3
        thr = torch.arange(4, device=targets.device).unsqueeze(0)
        coral_t = (targets.unsqueeze(1) > thr).float()
        loss_coral = F.binary_cross_entropy_with_logits(ordinal_logits.float(), coral_t)

        # Within-subject pairwise ranking loss
        same_subj = subj_ids.unsqueeze(1) == subj_ids.unsqueeze(0)
        label_diff = targets.unsqueeze(1) - targets.unsqueeze(0)  # (B, B) > 0 when i > j
        valid = same_subj & (label_diff > 0)
        if valid.any():
            score_diff = expected.unsqueeze(1) - expected.unsqueeze(0)
            margin = self.margin_per_level * label_diff.float()
            loss_rank = F.softplus(margin[valid] - score_diff[valid]).mean()
            rank_val = float(loss_rank.item())
        else:
            loss_rank = logits.new_zeros((), dtype=torch.float32)
            rank_val = 0.0

        total = loss_ce + self.mse_weight * loss_mse + self.coral_weight * loss_coral + self.rank_weight * loss_rank
        return total, rank_val


class GatedOrdinalV3(nn.Module):
    """v3 Unified Architecture: Visual + Emotion + Pain AUs (AU4/6/7/9/10/43) + Subject-Baseline Bio."""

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
        self.au_encoder = PainAUEncoder(au_seq_dim=12, au_stat_dim=36, out_dim=192, dropout=dropout)
        self.sensory_encoder = Sensory3x1DCNN(per_channel_dim=64, dropout=min(0.4, dropout))
        self.bio_stats_proj = nn.Sequential(
            nn.LayerNorm(36),
            nn.Linear(36, 128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        bio_dim = self.sensory_encoder.out_dim + 128  # 192 + 128 = 320
        self.fusion_gate = ModalityReliabilityGate4(
            vis_dim=vis_dim, emo_dim=256, au_dim=192, bio_dim=bio_dim, proj_dim=192, dropout=dropout
        )
        fd = self.fusion_gate.out_dim  # 768
        self.cls_head = nn.Sequential(
            nn.LayerNorm(fd), nn.Dropout(dropout), nn.Linear(fd, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, num_classes)
        )
        self.ordinal_head = nn.Sequential(
            nn.LayerNorm(fd), nn.Dropout(dropout), nn.Linear(fd, 128), nn.GELU(), nn.Linear(128, 4)
        )
        self.bio_aux_head = nn.Sequential(nn.LayerNorm(bio_dim), nn.Dropout(dropout), nn.Linear(bio_dim, num_classes))
        self.au_aux_head = nn.Sequential(nn.LayerNorm(192), nn.Dropout(dropout), nn.Linear(192, num_classes))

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
        au_seq: torch.Tensor,
        au_stats: torch.Tensor,
        bio_wave: torch.Tensor,
        bio_stats: torch.Tensor,
        modality_dropout: float = 0.0,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        z_vis = self.encode_video(frames)
        z_emo = self.emotion_encoder(f_emotion)
        z_au = self.au_encoder(au_seq, au_stats)
        z_bio = torch.cat([self.sensory_encoder(bio_wave), self.bio_stats_proj(bio_stats)], dim=-1)

        if self.training and modality_dropout > 0.0:
            bsz = z_vis.size(0)
            drop_v = (torch.rand(bsz, 1, device=z_vis.device) < modality_dropout).to(z_vis.dtype)
            drop_b = (torch.rand(bsz, 1, device=z_bio.device) < modality_dropout).to(z_bio.dtype)
            both = (drop_v > 0.5) & (drop_b > 0.5)
            drop_b = torch.where(both, torch.zeros_like(drop_b), drop_b)
            z_vis_f = z_vis * (1.0 - drop_v)
            z_bio_f = z_bio * (1.0 - drop_b)
        else:
            z_vis_f, z_bio_f = z_vis, z_bio

        fused, gates = self.fusion_gate(z_vis_f, z_emo, z_au, z_bio_f)
        logits = self.cls_head(fused)
        if not return_aux:
            return logits
        return {
            "logits": logits,
            "ordinal_logits": self.ordinal_head(fused),
            "bio_logits": self.bio_aux_head(z_bio),
            "au_logits": self.au_aux_head(z_au),
            "gates": gates,
        }
