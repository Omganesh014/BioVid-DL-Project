"""Central configuration for BioVid Parts A+B+C training (RTX 4050 6GB & Server RTX 6000 Ada 48GB)."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


PAIN_CLASSES: List[str] = ["BL1", "PA1", "PA2", "PA3", "PA4"]
TRIAGE_CLASSES: List[str] = ["No_Pain", "Mild_Moderate", "Severe_Pain"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
KINETICS_MEAN = (0.43216, 0.394666, 0.37645)
KINETICS_STD = (0.22803, 0.22145, 0.216989)


@dataclass
class LocalPipelineConfig:
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    db_root: Path = Path("/run/media/acernitro/Ventoy/DB")
    hsemotion_weights: Path = Path.home() / ".hsemotion" / "enet_b0_8_va_mtl.pt"
    profile: str = "rtx4050"

    # Existing splits & manifests
    splits_json: Path = field(init=False)
    inventory_csv: Path = field(init=False)
    part_c_manifest_csv: Path = field(init=False)
    legacy_cache_dir: Path = field(init=False)
    legacy_cache_manifest: Path = field(init=False)

    # Aligned cache (face crops + f_emotion + GSR/ECG/EMG)
    aligned_cache_dir: Path = field(init=False)
    aligned_emotion_dir: Path = field(init=False)
    aligned_manifest_csv: Path = field(init=False)

    # Outputs
    results_dir: Path = field(init=False)
    checkpoints_dir: Path = field(init=False)
    logs_dir: Path = field(init=False)
    plots_dir: Path = field(init=False)

    # Hardware & Training settings
    num_frames: int = 8
    image_size: int = 224
    r2plus1d_size: int = 112
    bio_channels: int = 3
    bio_length: int = 2816
    bio_fs: int = 512
    emotion_emb_dim: int = 1280
    emotion_logits_dim: int = 10
    emotion_feat_dim: int = 1290

    num_classes: int = 5
    epochs: int = 25
    effective_batch_size: int = 16
    lr: float = 1e-4
    backbone_lr: Optional[float] = None
    weight_decay: float = 1e-4
    dropout: float = 0.3
    label_smoothing: float = 0.0
    warmup_epochs: int = 0
    augment_reg: bool = False
    results_subdir: Optional[str] = None
    num_workers: int = 4
    seed: int = 42
    use_grad_ckpt: bool = True

    # Per-model micro-batch sizes
    batch_sizes: Dict[str, int] = field(default_factory=lambda: {
        "resnet50": 4,
        "vivit": 4,
        "CNNLSTM": 4,
        "3D_CNN": 4,
        "videoSwin": 4,
        "Multimodal_CNN": 8,
    })

    def __post_init__(self) -> None:
        if (self.project_root / "DB").exists():
            self.db_root = self.project_root / "DB"

        biovid_dl = self.project_root / "BioVid-DL"
        self.splits_json = biovid_dl / "shared/subject_splits/subject_splits.json"
        self.inventory_csv = biovid_dl / "shared/subject_splits/inventory_with_splits.csv"
        self.part_c_manifest_csv = biovid_dl / "Part_1_Pain_Recognition/preprocessing/part_c_segmented_manifest.csv"
        self.legacy_cache_dir = biovid_dl / "shared/cache/part1_pain"
        self.legacy_cache_manifest = biovid_dl / "shared/cache/part1_cached_manifest.csv"

        if self.profile == "server_48gb":
            self.num_frames = 16
            self.effective_batch_size = 32
            self.num_workers = 12
            self.use_grad_ckpt = False
            self.batch_sizes = {
                "resnet50": 32,
                "vivit": 32,
                "CNNLSTM": 32,
                "3D_CNN": 32,
                "videoSwin": 32,
                "Multimodal_CNN": 32,
            }
            self.aligned_cache_dir = biovid_dl / "shared/cache/aligned_abc_full_16f"
            self.aligned_emotion_dir = biovid_dl / "shared/cache/aligned_abc_full_16f_emotion"
            self.aligned_manifest_csv = biovid_dl / "shared/cache/aligned_abc_full_16f_manifest.csv"
            self.results_dir = self.project_root / "outputs/server_rtx6000_full"
        else:
            self.aligned_cache_dir = biovid_dl / "shared/cache/aligned_abc"
            self.aligned_emotion_dir = biovid_dl / "shared/cache/aligned_abc_emotion"
            self.aligned_manifest_csv = biovid_dl / "shared/cache/aligned_abc_manifest.csv"
            self.results_dir = self.project_root / "outputs/rtx4050_benchmark"

        if self.results_subdir:
            self.results_dir = self.project_root / "outputs" / self.results_subdir

        self.checkpoints_dir = self.results_dir / "checkpoints"
        self.logs_dir = self.results_dir / "logs"
        self.plots_dir = self.results_dir / "plots"

        for d in [self.aligned_cache_dir, self.results_dir, self.checkpoints_dir, self.logs_dir, self.plots_dir]:
            d.mkdir(parents=True, exist_ok=True)
        if self.profile == "server_48gb":
            self.aligned_emotion_dir.mkdir(parents=True, exist_ok=True)
