"""Part 2 Emotion + Sensory Spatio-Temporal Models (3D CNN and videoSwin kept separate)."""
from typing import Dict, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.video as video_models
from torchvision.models.video import R2Plus1D_18_Weights, Swin3D_T_Weights

from src.config import IMAGENET_MEAN, IMAGENET_STD, KINETICS_MEAN, KINETICS_STD
from src.models.sensory_1dcnn import EmotionFeatureEncoder, Sensory3x1DCNN


def to_kinetics_video_tensor(frames_imagenet: torch.Tensor, target_hw: int) -> torch.Tensor:
    """Converts ImageNet-normalized (B, T, C, H, W) -> Kinetics-400 normalized (B, C, T, H', W')."""
    b, t, c, h, w = frames_imagenet.shape
    im_mean = torch.tensor(IMAGENET_MEAN, device=frames_imagenet.device, dtype=frames_imagenet.dtype).view(1, 1, 3, 1, 1)
    im_std = torch.tensor(IMAGENET_STD, device=frames_imagenet.device, dtype=frames_imagenet.dtype).view(1, 1, 3, 1, 1)
    k_mean = torch.tensor(KINETICS_MEAN, device=frames_imagenet.device, dtype=frames_imagenet.dtype).view(1, 3, 1, 1, 1)
    k_std = torch.tensor(KINETICS_STD, device=frames_imagenet.device, dtype=frames_imagenet.dtype).view(1, 3, 1, 1, 1)

    raw_01 = torch.clamp(frames_imagenet * im_std + im_mean, 0.0, 1.0)
    if h != target_hw or w != target_hw:
        raw_01 = F.interpolate(raw_01.view(b * t, c, h, w), size=(target_hw, target_hw), mode="bilinear", align_corners=False)
        raw_01 = raw_01.view(b, t, c, target_hw, target_hw)
    vid_bcthw = raw_01.permute(0, 2, 1, 3, 4).contiguous()
    return (vid_bcthw - k_mean) / k_std


class _Part2Base(nn.Module):
    """Shared Emotion Cue + 3x1D-CNN Sensory fusion heads for Part 2 models."""

    def __init__(self, vis_dim: int, num_classes: int = 5, emotion_in_dim: int = 1290, dropout: float = 0.3):
        super().__init__()
        self.emotion_enc = EmotionFeatureEncoder(in_dim=emotion_in_dim, out_dim=256, dropout=dropout)
        self.sensory_enc = Sensory3x1DCNN(per_channel_dim=64, dropout=0.2)

        emo_dim = self.emotion_enc.out_dim   # 256
        bio_dim = self.sensory_enc.out_dim   # 192
        total_dim = vis_dim + emo_dim + bio_dim

        self.full_head = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Dropout(dropout),
            nn.Linear(total_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
        self.emotions_only_head = nn.Sequential(
            nn.LayerNorm(emo_dim),
            nn.Dropout(dropout),
            nn.Linear(emo_dim, 128),
            nn.GELU(),
            nn.Linear(128, num_classes),
        )
        self.emotion_sensory_head = nn.Sequential(
            nn.LayerNorm(emo_dim + bio_dim),
            nn.Dropout(dropout),
            nn.Linear(emo_dim + bio_dim, 128),
            nn.GELU(),
            nn.Linear(128, num_classes),
        )

    def encode_video(self, frames: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        frames: torch.Tensor,
        f_emotion: torch.Tensor,
        bio: torch.Tensor,
        mode: str = "full",
        return_all_heads: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        z_emo = self.emotion_enc(f_emotion)
        if mode == "emotions_only" and not return_all_heads:
            return self.emotions_only_head(z_emo)

        z_bio = self.sensory_enc(bio)
        if mode == "emotion_sensory" and not return_all_heads:
            return self.emotion_sensory_head(torch.cat([z_emo, z_bio], dim=-1))

        z_vis = self.encode_video(frames)
        full_logits = self.full_head(torch.cat([z_vis, z_emo, z_bio], dim=-1))
        if not return_all_heads:
            return full_logits

        return {
            "full": full_logits,
            "emotions_only": self.emotions_only_head(z_emo),
            "emotion_sensory": self.emotion_sensory_head(torch.cat([z_emo, z_bio], dim=-1)),
        }


class Part2_3DCNN_EmotionSensory(_Part2Base):
    """Part 2 Model 1: 3D CNN (r2plus1d_18 @ 112x112 Kinetics-400) + Emotion Cue + 3x1D-CNN."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True, dropout: float = 0.3):
        backbone = video_models.r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None)
        vis_dim = backbone.fc.in_features  # 512
        backbone.fc = nn.Identity()
        super().__init__(vis_dim=vis_dim, num_classes=num_classes, dropout=dropout)
        self.video_backbone = backbone

    def encode_video(self, frames: torch.Tensor) -> torch.Tensor:
        vid = to_kinetics_video_tensor(frames, target_hw=112)
        return self.video_backbone(vid)


class Part2_VideoSwin_EmotionSensory(_Part2Base):
    """Part 2 Model 2: videoSwin (swin3d_t @ 224x224) + Emotion Cue + 3x1D-CNN."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True, dropout: float = 0.3):
        backbone = video_models.swin3d_t(weights=Swin3D_T_Weights.KINETICS400_V1 if pretrained else None)
        vis_dim = backbone.head.in_features  # 768
        backbone.head = nn.Identity()
        super().__init__(vis_dim=vis_dim, num_classes=num_classes, dropout=dropout)
        self.video_backbone = backbone

    def encode_video(self, frames: torch.Tensor) -> torch.Tensor:
        vid = to_kinetics_video_tensor(frames, target_hw=224)
        return self.video_backbone(vid)
