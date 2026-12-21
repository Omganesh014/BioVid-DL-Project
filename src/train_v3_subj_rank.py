"""v3 Trainer: Subject-Baseline Bio + Pain AUs + Pairwise Subject Ranking Loss + 2-Stage FT + 5-Fold CV."""
import argparse
import collections
import csv
import gc
import json
import time
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, Sampler

from src.calibrate_and_ensemble import (
    eval_metrics,
    fit_binary_threshold,
    fit_temperature,
    softmax_np,
    subject_cluster_bootstrap_ci,
)
from src.config import LocalPipelineConfig
from src.models.gated_v3 import GatedOrdinalV3, SubjectPairwiseRankingLossV3
from src.train_eval import _prepare_frames, set_seed
from src.train_v2_gated_ordinal import make_subject_cv_split


class SubjectGroupedBatchSampler(Sampler[List[int]]):
    """Packs subjects_per_batch * clips_per_subj samples per batch for rich within-subject ranking pairs."""

    def __init__(self, subj_ids: np.ndarray, subjects_per_batch: int = 8, clips_per_subj: int = 4, seed: int = 42):
        self.by_subj: Dict[int, List[int]] = collections.defaultdict(list)
        for i, s in enumerate(subj_ids):
            self.by_subj[int(s)].append(i)
        self.subjs = sorted(self.by_subj.keys())
        self.spb = subjects_per_batch
        self.cps = clips_per_subj
        self.bs = self.spb * self.cps
        self.n_samples = len(subj_ids)
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return self.n_samples // self.bs

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        pools = {s: rng.permutation(idxs).tolist() for s, idxs in self.by_subj.items()}
        ptrs = {s: 0 for s in self.subjs}
        batches: List[List[int]] = []
        n_batches = len(self)
        for _ in range(n_batches):
            chosen_s = rng.choice(self.subjs, size=min(self.spb, len(self.subjs)), replace=False)
            batch = []
            for s in chosen_s:
                s = int(s)
                pool = pools[s]
                for _k in range(self.cps):
                    if ptrs[s] >= len(pool):
                        pool = rng.permutation(self.by_subj[s]).tolist()
                        pools[s] = pool
                        ptrs[s] = 0
                    batch.append(pool[ptrs[s]])
                    ptrs[s] += 1
            batches.append(batch)
        return iter(batches)


class V3BioVidDataset(Dataset):
    """Loads cached uint8 frames, HSEmotion, subject-baseline-norm bio waves/stats, and real Pain AUs."""

    def __init__(self, manifest_df: pd.DataFrame, orig_indices: np.ndarray, subj_map: Dict[str, int], project_root: Path):
        self.df = manifest_df.reset_index(drop=True)
        self.orig_indices = orig_indices
        self.subj_ids = np.array([subj_map[str(s)] for s in self.df["canonical_subject"]], dtype=np.int64)
        self.project_root = project_root
        self.v3_dir = project_root / "BioVid-DL/shared/cache/v3_features"
        # Lazy per-worker mmap handles
        self._bio_w = None
        self._bio_f = None
        self._au_s = None
        self._au_f = None

    def _ensure_mmap(self):
        if self._bio_w is None:
            self._bio_w = np.load(self.v3_dir / "subj_bio_waves.npy", mmap_mode="r")
            self._bio_f = np.load(self.v3_dir / "subj_bio_feats.npy", mmap_mode="r")
            self._au_s = np.load(self.v3_dir / "pain_aus_subj_norm.npy", mmap_mode="r")
            self._au_f = np.load(self.v3_dir / "pain_aus_stats.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        self._ensure_mmap()
        r = self.df.iloc[idx]
        oi = int(self.orig_indices[idx])
        frames_u8 = np.load(self.project_root / str(r["cache_path"]))["frames"]
        emo = np.load(self.project_root / str(r["emotion_path"])).astype(np.float32)
        return {
            "frames": torch.from_numpy(np.ascontiguousarray(frames_u8)),
            "f_emotion": torch.from_numpy(emo),
            "au_seq": torch.from_numpy(np.array(self._au_s[oi], dtype=np.float32)),
            "au_stats": torch.from_numpy(np.array(self._au_f[oi], dtype=np.float32)),
            "bio_wave": torch.from_numpy(np.array(self._bio_w[oi], dtype=np.float32)),
            "bio_stats": torch.from_numpy(np.array(self._bio_f[oi], dtype=np.float32)),
            "label": torch.tensor(int(r["class_id"]), dtype=torch.long),
            "subj_id": torch.tensor(int(self.subj_ids[idx]), dtype=torch.long),
        }


def _build_v3_loaders(df_split: pd.DataFrame, cfg: LocalPipelineConfig, batch_size: int = 32):
    subjs = sorted(df_split["canonical_subject"].astype(str).unique())
    subj_map = {s: i for i, s in enumerate(subjs)}

    tr_mask = (df_split["split"] == "train").to_numpy()
    va_mask = (df_split["split"] == "val").to_numpy()
    te_mask = (df_split["split"] == "test").to_numpy()

    tr_df = df_split[tr_mask].reset_index(drop=True)
    va_df = df_split[va_mask].reset_index(drop=True)
    te_df = df_split[te_mask].reset_index(drop=True)
    assert set(tr_df["canonical_subject"]).isdisjoint(va_df["canonical_subject"])
    assert set(tr_df["canonical_subject"]).isdisjoint(te_df["canonical_subject"])
    assert set(va_df["canonical_subject"]).isdisjoint(te_df["canonical_subject"])

    tr_ds = V3BioVidDataset(tr_df, np.where(tr_mask)[0], subj_map, cfg.project_root)
    va_ds = V3BioVidDataset(va_df, np.where(va_mask)[0], subj_map, cfg.project_root)
    te_ds = V3BioVidDataset(te_df, np.where(te_mask)[0], subj_map, cfg.project_root)

    nw = min(12, cfg.num_workers)
    kw = {"num_workers": nw, "pin_memory": True, "persistent_workers": nw > 0}
    if nw > 0:
        kw["prefetch_factor"] = 4
    sampler = SubjectGroupedBatchSampler(tr_ds.subj_ids, subjects_per_batch=8, clips_per_subj=4, seed=cfg.seed)
    tr_loader = DataLoader(tr_ds, batch_sampler=sampler, **kw)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, **kw)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, **kw)
    return tr_loader, va_loader, te_loader, va_df["canonical_subject"].astype(str).to_numpy(), te_df["canonical_subject"].astype(str).to_numpy()


@torch.inference_mode()
def evaluate_v3(model: GatedOrdinalV3, loader: DataLoader, device: torch.device):
    model.eval()
    ce = nn.CrossEntropyLoss()
    tot_loss, n_seen = 0.0, 0
    l_all, p_all, t_all, g_all = [], [], [], []
    for batch in loader:
        frames = _prepare_frames(batch["frames"], device, is_training=False)
        f_emo = batch["f_emotion"].to(device, non_blocking=True)
        au_seq = batch["au_seq"].to(device, non_blocking=True)
        au_st = batch["au_stats"].to(device, non_blocking=True)
        bw = batch["bio_wave"].to(device, non_blocking=True)
        bs_t = batch["bio_stats"].to(device, non_blocking=True)
        tgt = batch["label"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(frames, f_emo, au_seq, au_st, bw, bs_t, modality_dropout=0.0, return_aux=True)
            loss = ce(out["logits"], tgt)
        bsz = tgt.size(0)
        tot_loss += float(loss.item()) * bsz
        n_seen += bsz
        lf = out["logits"].float()
        l_all.append(lf.cpu().numpy())
        p_all.append(F.softmax(lf, dim=-1).cpu().numpy())
        t_all.append(tgt.cpu().numpy())
        g_all.append(out["gates"].float().cpu().numpy())
    return (
        tot_loss / max(1, n_seen),
        np.concatenate(l_all),
        np.concatenate(p_all),
        np.concatenate(t_all),
        np.concatenate(g_all),
    )


def _stage_opt_v3(model: GatedOrdinalV3, head_lr: float, bb_lr: float, wd: float, freeze_bb: bool) -> AdamW:
    model.set_backbone_trainable(not freeze_bb)
    groups: Dict[Tuple[float, float], List[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr = bb_lr if name.startswith("video_backbone.") else head_lr
        w_d = 0.0 if (p.ndim < 2 or name.endswith(".bias")) else wd
        groups.setdefault((lr, w_d), []).append(p)
    return AdamW([{"params": ps, "lr": lr, "weight_decay": w_d} for (lr, w_d), ps in groups.items()])


def fit_ordinal_cutpoints(val_probs: np.ndarray, val_targets: np.ndarray) -> np.ndarray:
    """Coordinate search for 4 monotonic cutpoints over expected pain maximizing 5-class val accuracy."""
    exp = val_probs @ np.arange(5, dtype=np.float64)
    cuts = np.array([0.8, 1.6, 2.4, 3.2], dtype=np.float64)
    for step in [0.25, 0.1, 0.05]:
        for _ in range(4):
            for k in range(4):
                lo = 0.05 if k == 0 else cuts[k - 1] + 0.08
                hi = 3.95 if k == 3 else cuts[k + 1] - 0.08
                best_c, best_acc = cuts[k], -1.0
                for cand in np.arange(max(lo, cuts[k] - 3 * step), min(hi, cuts[k] + 3 * step) + 1e-6, step):
                    tmp = cuts.copy()
                    tmp[k] = cand
                    pred = np.digitize(exp, tmp)
                    acc = float((pred == val_targets).mean())
                    if acc > best_acc:
                        best_acc, best_c = acc, float(cand)
                cuts[k] = best_c
    return cuts


def train_v3_model(
    model_type: str,
    df_split: pd.DataFrame,
    cfg: LocalPipelineConfig,
    out_dir: Path,
    tag: str,
    epochs: int = 10,
    freeze_epochs: int = 2,
    head_lr: float = 1e-4,
    backbone_lr: float = 3e-5,
    weight_decay: float = 1e-3,
    dropout: float = 0.35,
    label_smoothing: float = 0.05,
    modality_dropout: float = 0.15,
    rank_weight: float = 0.6,
) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    logs_dir = out_dir / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GatedOrdinalV3(backbone_type=model_type, num_classes=5, dropout=dropout, pretrained=True).to(device)
    criterion = SubjectPairwiseRankingLossV3(label_smoothing=label_smoothing, mse_weight=0.5, coral_weight=0.3, rank_weight=rank_weight, margin_per_level=0.4).to(device)
    aux_ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    tr_loader, va_loader, te_loader, va_subjs, te_subjs = _build_v3_loaders(df_split, cfg, batch_size=32)
    optimizer = _stage_opt_v3(model, head_lr=head_lr, bb_lr=backbone_lr, wd=weight_decay, freeze_bb=(freeze_epochs > 0))
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, freeze_epochs if freeze_epochs > 0 else epochs), eta_min=1e-5)

    best_val_loss = float("inf")
    best_epoch = 0
    best_ckpt = ckpt_dir / f"{tag}_best.pt"
    history = []

    print(f"\n{'='*78}")
    print(f"[v3:{tag}] backbone={model_type} | ep={epochs} (freeze={freeze_epochs}) | rank_w={rank_weight} | 4-way gate + Pain AUs + Subj-Base Bio")
    print(f"{'='*78}", flush=True)

    for ep in range(1, epochs + 1):
        if freeze_epochs > 0 and ep == freeze_epochs + 1:
            print(f"[v3:{tag}] Stage 2: Unfreezing visual backbone at lr={backbone_lr}", flush=True)
            optimizer = _stage_opt_v3(model, head_lr=head_lr * 0.7, bb_lr=backbone_lr, wd=weight_decay, freeze_bb=False)
            scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs - freeze_epochs), eta_min=1e-6)

        t0 = time.time()
        model.train()
        run_loss, run_rank, correct, n_seen = 0.0, 0.0, 0, 0
        for batch in tr_loader:
            frames = _prepare_frames(batch["frames"], device, is_training=True)
            f_emo = batch["f_emotion"].to(device, non_blocking=True)
            au_seq = batch["au_seq"].to(device, non_blocking=True)
            au_st = batch["au_stats"].to(device, non_blocking=True)
            bw = batch["bio_wave"].to(device, non_blocking=True)
            bs_t = batch["bio_stats"].to(device, non_blocking=True)
            tgt = batch["label"].to(device, non_blocking=True)
            s_id = batch["subj_id"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(frames, f_emo, au_seq, au_st, bw, bs_t, modality_dropout=modality_dropout, return_aux=True)
                loss_main, r_val = criterion(out["logits"], out["ordinal_logits"], tgt, s_id)
                loss = loss_main + 0.20 * aux_ce(out["bio_logits"], tgt) + 0.15 * aux_ce(out["au_logits"], tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            bsz = tgt.size(0)
            run_loss += float(loss.item()) * bsz
            run_rank += r_val * bsz
            correct += int((out["logits"].argmax(dim=1) == tgt).sum().item())
            n_seen += bsz

        scheduler.step()
        val_loss, v_log, v_prob, v_tgt, v_gates = evaluate_v3(model, va_loader, device)
        vm = eval_metrics(v_prob, v_tgt, tau=0.5)
        dt = time.time() - t0
        saved = ""
        if val_loss < best_val_loss:
            best_val_loss, best_epoch = val_loss, ep
            torch.save(model.state_dict(), best_ckpt)
            saved = " [BEST VAL SAVED]"
        mg = v_gates.mean(axis=0)
        row = {
            "epoch": ep,
            "train_loss": round(run_loss / max(1, n_seen), 4),
            "train_rank": round(run_rank / max(1, n_seen), 4),
            "train_acc": round(correct / max(1, n_seen), 4),
            "val_loss": round(val_loss, 4),
            "val_cls5_acc": round(vm["cls5_acc"], 4),
            "val_cls5_f1": round(vm["cls5_f1"], 4),
            "val_qwk": round(vm["qwk"], 4),
            "val_f1_pa2": round(vm["f1_pa2"], 4),
            "val_bin_acc": round(vm["bin_acc"], 4),
            "val_bin_auroc": round(vm["bin_auroc"], 4),
            "gate_vis": round(float(mg[0]), 3),
            "gate_emo": round(float(mg[1]), 3),
            "gate_au": round(float(mg[2]), 3),
            "gate_bio": round(float(mg[3]), 3),
            "dt_sec": round(dt, 2),
        }
        history.append(row)
        print(
            f"Ep [{ep:02d}/{epochs}] ({dt:.1f}s) | Tr Acc {row['train_acc']:.4f} Rk {row['train_rank']:.3f} | "
            f"Val Loss {val_loss:.4f} 5Cls {vm['cls5_acc']:.4f} QWK {vm['qwk']:+.3f} PA2 {vm['f1_pa2']:.3f} "
            f"Bin {vm['bin_acc']:.4f} AUC {vm['bin_auroc']:.4f} | G[V={mg[0]:.2f} E={mg[1]:.2f} A={mg[2]:.2f} B={mg[3]:.2f}]{saved}",
            flush=True,
        )

    pd.DataFrame(history).to_csv(logs_dir / f"{tag}_history.csv", index=False)

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    _, v_log, v_prob, v_tgt, v_gates = evaluate_v3(model, va_loader, device)
    _, t_log, t_prob, t_tgt, t_gates = evaluate_v3(model, te_loader, device)
    np.savez_compressed(logs_dir / f"{tag}_val_logits.npz", logits=v_log, probs=v_prob, targets=v_tgt, subjects=va_subjs, gates=v_gates)
    np.savez_compressed(logs_dir / f"{tag}_test_logits.npz", logits=t_log, probs=t_prob, targets=t_tgt, subjects=te_subjs, gates=t_gates)

    T = fit_temperature(v_log, v_tgt)
    v_cal = softmax_np(v_log, T)
    t_cal = softmax_np(t_log, T)
    tau = fit_binary_threshold(v_cal, v_tgt)
    cuts = fit_ordinal_cutpoints(v_cal, v_tgt)
    t_exp = t_cal @ np.arange(5, dtype=np.float64)
    cut_acc5 = float((np.digitize(t_exp, cuts) == t_tgt).mean())

    m_raw = eval_metrics(t_prob, t_tgt, tau=0.5)
    m_cal = eval_metrics(t_cal, t_tgt, tau=tau)
    ci = subject_cluster_bootstrap_ci(t_cal, t_tgt, te_subjs, tau=tau, n_boot=2000)

    print(
        f"  [TEST RAW {tag}] 5Cls={m_raw['cls5_acc']:.4f} F1={m_raw['cls5_f1']:.4f} QWK={m_raw['qwk']:+.4f} PA2={m_raw['f1_pa2']:.4f} | "
        f"3Cls={m_raw['triage3_acc']:.4f} | Bin={m_raw['bin_acc']:.4f} AUC={m_raw['bin_auroc']:.4f}",
        flush=True,
    )
    print(
        f"  [TEST CAL {tag}] T={T:.3f} tau={tau:.3f} cut5={cut_acc5:.4f} | 5Cls={m_cal['cls5_acc']:.4f} CI={ci['cls5_acc']} QWK={m_cal['qwk']:+.4f} | "
        f"3Cls={m_cal['triage3_acc']:.4f} | Bin={m_cal['bin_acc']:.4f} CI={ci['bin_acc']} AUC={m_cal['bin_auroc']:.4f}",
        flush=True,
    )

    del model, optimizer, scheduler, tr_loader, va_loader, te_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "tag": tag,
        "backbone": model_type,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "val_T": round(T, 4),
        "val_tau": round(tau, 4),
        "val_cuts": [round(float(c), 3) for c in cuts],
        "test_cutpoint_cls5_acc": round(cut_acc5, 4),
        "test_raw": {k: round(float(v), 4) for k, v in m_raw.items()},
        "test_cal": {k: round(float(v), 4) for k, v in m_cal.items()},
        "ci95": {k: [float(v[0]), float(v[1])] for k, v in ci.items()},
        "mean_test_gates": [round(float(x), 4) for x in t_gates.mean(axis=0).tolist()],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="Multimodal_CNN,3D_CNN,videoSwin")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--out-subdir", type=str, default="server_rtx6000_v3")
    parser.add_argument("--cv-folds", type=int, default=0)
    parser.add_argument("--fold", type=int, default=-1)
    args = parser.parse_args()

    cfg = LocalPipelineConfig(profile="server_48gb", epochs=args.epochs)
    set_seed(cfg.seed)
    out_dir = cfg.project_root / "outputs" / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_csv(cfg.aligned_manifest_csv)
    model_list = [m.strip() for m in args.models.split(",") if m.strip()]

    summary_path = out_dir / "v3_summary.json"
    summary: Dict = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    if args.cv_folds > 0:
        folds = [args.fold] if args.fold >= 0 else list(range(args.cv_folds))
        for m in model_list:
            for fk in folds:
                tag = f"{m}_v3_cv5_f{fk}"
                if tag in summary:
                    print(f"[SKIP] Already completed {tag}")
                    continue
                df_f = make_subject_cv_split(manifest_df, fold=fk, n_folds=args.cv_folds, seed=cfg.seed)
                summary[tag] = train_v3_model(m, df_f, cfg, out_dir, tag=tag, epochs=args.epochs, freeze_epochs=args.freeze_epochs)
                summary_path.write_text(json.dumps(summary, indent=2))
    else:
        for m in model_list:
            tag = f"{m}_v3"
            if tag in summary:
                print(f"[SKIP] Already completed {tag}")
                continue
            summary[tag] = train_v3_model(m, manifest_df, cfg, out_dir, tag=tag, epochs=args.epochs, freeze_epochs=args.freeze_epochs)
            summary_path.write_text(json.dumps(summary, indent=2))

    print(f"V3 RUN COMPLETE -> {summary_path}")


if __name__ == "__main__":
    main()
