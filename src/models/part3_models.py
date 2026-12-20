"""Part 3 Multimodal CNN combining visual, emotion/affect, and 3x1D-CNN physiological branches."""
from typing import Dict, Union

import torch
import torch.nn as nn
import torchvision.models as tv_models
from torchvision.models import ResNet18_Weights

from src.models.sensory_1dcnn import EmotionFeatureEncoder, Sensory3x1DCNN


class MultimodalCNN(nn.Module):
    """Part 3 Model: Multimodal CNN with modular modes (video_only, emotions_only, video_plus_emotions, full)."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        vis_base = tv_models.resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.visual_encoder = nn.Sequential(*list(vis_base.children())[:-1])
        vis_dim = vis_base.fc.in_features  # 512

        self.emotion_encoder = EmotionFeatureEncoder(in_dim=1290, out_dim=256, dropout=dropout)
        self.sensory_encoder = Sensory3x1DCNN(per_channel_dim=64, dropout=0.2)

        emo_dim = self.emotion_encoder.out_dim  # 256
        bio_dim = self.sensory_encoder.out_dim  # 192

        self.video_only_head = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Dropout(dropout),
            nn.Linear(vis_dim, 128),
            nn.GELU(),
            nn.Linear(128, num_classes),
        )
        self.emotions_only_head = nn.Sequential(
            nn.LayerNorm(emo_dim),
            nn.Dropout(dropout),
            nn.Linear(emo_dim, 128),
            nn.GELU(),
            nn.Linear(128, num_classes),
        )
        self.video_plus_emotions_head = nn.Sequential(
            nn.LayerNorm(vis_dim + emo_dim),
            nn.Dropout(dropout),
            nn.Linear(vis_dim + emo_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
        self.full_head = nn.Sequential(
            nn.LayerNorm(vis_dim + emo_dim + bio_dim),
            nn.Dropout(dropout),
            nn.Linear(vis_dim + emo_dim + bio_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def encode_modalities(
        self,
        frames: torch.Tensor,
        f_emotion: torch.Tensor,
        bio: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        b, t, c, h, w = frames.shape
        z_vis = self.visual_encoder(frames.view(b * t, c, h, w)).view(b, t, -1).mean(dim=1)
        z_emo = self.emotion_encoder(f_emotion)
        z_bio = self.sensory_encoder(bio)
        return {"video": z_vis, "emotion": z_emo, "sensory": z_bio}

    def forward(
        self,
        frames: torch.Tensor,
        f_emotion: torch.Tensor,
        bio: torch.Tensor,
        mode: str = "full",
        return_all_heads: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        feats = self.encode_modalities(frames, f_emotion, bio)
        z_vis, z_emo, z_bio = feats["video"], feats["emotion"], feats["sensory"]

        if not return_all_heads:
            if mode == "video_only":
                return self.video_only_head(z_vis)
            if mode == "emotions_only":
                return self.emotions_only_head(z_emo)
            if mode == "video_plus_emotions":
                return self.video_plus_emotions_head(torch.cat([z_vis, z_emo], dim=-1))
            return self.full_head(torch.cat([z_vis, z_emo, z_bio], dim=-1))

        return {
            "full": self.full_head(torch.cat([z_vis, z_emo, z_bio], dim=-1)),
            "video_only": self.video_only_head(z_vis),
            "emotions_only": self.emotions_only_head(z_emo),
            "video_plus_emotions": self.video_plus_emotions_head(torch.cat([z_vis, z_emo], dim=-1)),
        }
