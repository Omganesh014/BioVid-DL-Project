"""Modular PyTorch architectures for BioVid Parts 1, 2, and 3."""
from src.models.part1_models import DualStreamCNNLSTM, DualStreamResNet50, DualStreamViViT
from src.models.part2_models import Part2_3DCNN_EmotionSensory, Part2_VideoSwin_EmotionSensory
from src.models.part3_models import MultimodalCNN
from src.models.sensory_1dcnn import EmotionFeatureEncoder, Sensory3x1DCNN

__all__ = [
    "DualStreamResNet50",
    "DualStreamViViT",
    "DualStreamCNNLSTM",
    "Part2_3DCNN_EmotionSensory",
    "Part2_VideoSwin_EmotionSensory",
    "MultimodalCNN",
    "Sensory3x1DCNN",
    "EmotionFeatureEncoder",
]
