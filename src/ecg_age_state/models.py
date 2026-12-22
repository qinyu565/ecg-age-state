"""Model definitions, checkpoint loaders, training routines, and frozen inference helpers.

Covers all 28 neural networks evaluated in the manuscript:
  - 12 single-lead 5-block CNN age models (~360k params): Lead II/V5 × all/healthy × 3 seeds
  - 12 single-lead 17-layer ResNet age models (~2.9M params): Lead II/V5 × all/healthy × 3 seeds
  - 3 Lead II interval positive-control CNNs: PR, QRS, and QT interval predictors
  - 1 public 12-lead clinical ResNet model (Lima et al., Nat Commun 2021; Zenodo v1.0.0)
    run with the official ×2 voltage scale factor (`scale=2.0`).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .paths import LIMA_MODEL_DIR, LIMA_WEIGHTS_SHA256, resolve_single_lead_checkpoint
from .vendor_lima_resnet import ResNet1d

SINGLE_LEAD_GROUPS = [
    "II_CNN_all",
    "II_CNN_healthy",
    "II_ResNet_all",
    "II_ResNet_healthy",
    "V5_CNN_all",
    "V5_CNN_healthy",
    "V5_ResNet_all",
    "V5_ResNet_healthy",
]

POSITIVE_CONTROL_NAMES = [
    "ctrl_PR_Int_Global_II",
    "ctrl_QRS_Dur_Global_II",
    "ctrl_QT_Int_Global_II",
]


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure_cpu_runtime(threads: int = 4) -> None:
    """Apply deterministic CPU thread settings matching manuscript verification runs."""
    torch.set_num_threads(threads)
    torch.backends.nnpack.set_flags(False)


def build_cnn(mean: float = 0.0, sd: float = 1.0, width: int = 48) -> nn.Module:
    """5-block 1D CNN (~360,000 parameters) for 250-sample single-lead median beats."""

    def _blk(cin: int, cout: int, k: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv1d(cin, cout, k, padding=k // 2, bias=False),
            nn.BatchNorm1d(cout),
            nn.ReLU(),
        )

    w = width

    class SingleBeatCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                _blk(1, w, 7),
                nn.MaxPool1d(2),
                _blk(w, 2 * w, 7),
                nn.MaxPool1d(2),
                _blk(2 * w, 3 * w, 5),
                nn.MaxPool1d(2),
                _blk(3 * w, 4 * w, 5),
                nn.MaxPool1d(2),
                _blk(4 * w, 4 * w, 3),
            )
            self.head = nn.Sequential(nn.Linear(4 * w, 64), nn.ReLU(), nn.Linear(64, 1))
            self.register_buffer("mean", torch.tensor(float(mean)))
            self.register_buffer("sd", torch.tensor(float(sd)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.features(x).mean(-1)).squeeze(-1) * self.sd + self.mean

    return SingleBeatCNN()


def build_resnet(mean: float = 0.0, sd: float = 1.0, width: int = 32) -> nn.Module:
    """17-layer 1D ResNet (~2.9M parameters) for 250-sample single-lead median beats."""

    class ResBlock(nn.Module):
        def __init__(self, cin: int, cout: int, stride: int) -> None:
            super().__init__()
            self.c1 = nn.Conv1d(cin, cout, 9, stride, 4, bias=False)
            self.b1 = nn.BatchNorm1d(cout)
            self.c2 = nn.Conv1d(cout, cout, 9, 1, 4, bias=False)
            self.b2 = nn.BatchNorm1d(cout)
            self.sk = (
                nn.Sequential()
                if (cin == cout and stride == 1)
                else nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
            )
            self.r = nn.ReLU()
            self.dp = nn.Dropout(0.1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.r(self.b2(self.c2(self.dp(self.r(self.b1(self.c1(x)))))) + self.sk(x))

    w = width
    layers: list[nn.Module] = [nn.Conv1d(1, w, 15, 1, 7, bias=False), nn.BatchNorm1d(w), nn.ReLU()]
    prev = w
    for idx, ch in enumerate([w, w, 2 * w, 2 * w, 4 * w, 4 * w, 8 * w, 8 * w]):
        layers.append(ResBlock(prev, ch, 2 if idx % 2 == 1 else 1))
        prev = ch

    class SingleBeatResNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.Linear(prev, 64), nn.ReLU(), nn.Linear(64, 1))
            self.register_buffer("mean", torch.tensor(float(mean)))
            self.register_buffer("sd", torch.tensor(float(sd)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.features(x).mean(-1)).squeeze(-1) * self.sd + self.mean

    return SingleBeatResNet()


def load_single_lead_model(arch: str, run_name: str, models_root: Path | None = None) -> nn.Module:
    """Load a frozen single-lead CNN or ResNet checkpoint on CPU in eval mode."""
    ckpt = resolve_single_lead_checkpoint(arch, run_name, models_root=models_root)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    builder = build_cnn if arch.strip().lower() == "cnn" else build_resnet
    model = builder(float(sd["mean"]), float(sd["sd"]))
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def load_lead_model_groups(
    lead: str,
    models_root: Path | None = None,
    include_controls: bool = True,
) -> tuple[dict[str, list[nn.Module]], dict[str, nn.Module]]:
    """Load the 4 three-seed model groups (12 models) for a given lead (`II` or `V5`),
    plus the 3 Lead II interval positive-control CNNs when requested.
    """
    groups: dict[str, list[nn.Module]] = {}
    for arch in ("CNN", "ResNet"):
        for pop in ("all", "healthy"):
            gkey = f"{lead}_{arch}_{pop}"
            groups[gkey] = [
                load_single_lead_model(arch, f"age_{lead}_{pop}_s{seed}", models_root=models_root)
                for seed in (0, 1, 2)
            ]
    ctrls: dict[str, nn.Module] = {}
    if include_controls and lead == "II":
        for cname in POSITIVE_CONTROL_NAMES:
            ctrls[cname] = load_single_lead_model("CNN", cname, models_root=models_root)
    return groups, ctrls


@torch.inference_mode()
def predict_single_lead(model: nn.Module, x: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Run batched inference on `(N, 1, 250)` or `(N, 250)` single-lead median beats."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, None, :]
    if len(arr) == 0:
        return np.zeros(0, dtype=np.float64)
    model.eval()
    preds = []
    for i in range(0, len(arr), batch_size):
        chunk = np.ascontiguousarray(arr[i : i + batch_size], dtype=np.float32)
        preds.append(model(torch.from_numpy(chunk)).numpy())
    return np.concatenate(preds).astype(np.float64)


def predict_lead_ensemble(
    x: np.ndarray,
    groups: dict[str, list[nn.Module]],
    ctrls: dict[str, nn.Module] | None = None,
    batch_size: int = 1024,
) -> dict[str, np.ndarray]:
    """Compute 3-seed group means, population sub-means, 4-group lead mean, and control predictions."""
    out: dict[str, np.ndarray] = {}
    for gname, models in groups.items():
        seed_preds = [predict_single_lead(m, x, batch_size=batch_size) for m in models]
        out[gname] = np.mean(seed_preds, axis=0)

    lead = next(iter(groups)).split("_")[0]
    all_keys = [k for k in groups if k.endswith("_all")]
    hlt_keys = [k for k in groups if k.endswith("_healthy")]
    out[f"{lead}_all2"] = np.mean([out[k] for k in all_keys], axis=0)
    out[f"{lead}_healthy2"] = np.mean([out[k] for k in hlt_keys], axis=0)
    out[f"{lead}_four"] = np.mean([out[k] for k in groups], axis=0)

    if ctrls:
        for cname, model in ctrls.items():
            out[cname] = predict_single_lead(model, x, batch_size=batch_size)
    return out


def load_lima_12lead_model(
    model_dir: str | Path | None = None,
    verify_sha256: bool = True,
) -> ResNet1d:
    """Load the frozen public 12-lead ResNet1d model of Lima et al. (Zenodo v1.0.0)."""
    try:
        from numpy._core.multiarray import scalar
    except ImportError:
        from numpy.core.multiarray import scalar  # type: ignore[no-redef]

    mdir = Path(model_dir) if model_dir is not None else LIMA_MODEL_DIR
    cfg_path = mdir / "config.json"
    weights_path = mdir / "model.pth"
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Lima 12-lead weights not found at {weights_path}. "
            "Download version 1.0.0 from https://doi.org/10.5281/zenodo.4892365 and unpack into models/lima_age/model/."
        )
    if verify_sha256:
        actual = sha256_file(weights_path)
        if actual != LIMA_WEIGHTS_SHA256:
            raise ValueError(f"SHA256 mismatch for {weights_path}: expected {LIMA_WEIGHTS_SHA256}, got {actual}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    net = ResNet1d(
        input_dim=(12, cfg["seq_length"]),
        blocks_dim=list(zip(cfg["net_filter_size"], cfg["net_seq_lengh"])),
        n_classes=1,
        kernel_size=cfg["kernel_size"],
        dropout_rate=cfg["dropout_rate"],
    ).cpu().eval()

    np_dtypes = getattr(np, "dtypes", None)
    dtype_classes = (
        [getattr(np_dtypes, n) for n in dir(np_dtypes) if n.endswith("DType")]
        if np_dtypes is not None
        else []
    )
    allowed = [(scalar, "numpy.core.multiarray.scalar"), np.dtype] + dtype_classes
    with torch.serialization.safe_globals(allowed):
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["model"], strict=True)
    return net


@torch.inference_mode()
def predict_lima_12lead(
    net: nn.Module,
    inputs: np.ndarray | list[np.ndarray],
    scale: float = 2.0,
    batch_size: int = 64,
) -> np.ndarray:
    """Run batched CPU inference on 400 Hz padded `(N, 12, 4096)` ECGs using official `scale=2.0`."""
    x = np.asarray(inputs, dtype=np.float32) * np.float32(scale)
    if len(x) == 0:
        return np.zeros(0, dtype=np.float64)
    preds = []
    for i in range(0, len(x), batch_size):
        chunk = np.ascontiguousarray(x[i : i + batch_size], dtype=np.float32)
        preds.append(net(torch.from_numpy(chunk)).numpy().reshape(-1))
    return np.concatenate(preds).astype(np.float64)


def train_single_lead_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    arch: str = "CNN",
    seed: int = 0,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    threads: int = 4,
) -> tuple[nn.Module, list[dict[str, float]], np.ndarray]:
    """Train a single-lead CNN or ResNet with exact manuscript hyperparameters (Supplemental Methods)."""
    configure_cpu_runtime(threads=threads)
    mean = float(np.mean(y_train))
    sd = float(np.std(y_train))
    torch.manual_seed(seed)
    rs = np.random.RandomState(seed)

    builder = build_cnn if arch.strip().lower() == "cnn" else build_resnet
    model = builder(mean, sd)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * math.ceil(len(x_train) / batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.15)
    beta = 0.25 * sd

    x_tr = np.ascontiguousarray(x_train, dtype=np.float32)
    y_tr = np.ascontiguousarray(y_train, dtype=np.float32)
    x_va = np.ascontiguousarray(x_val, dtype=np.float32)
    y_va = np.ascontiguousarray(y_val, dtype=np.float64)

    history: list[dict[str, float]] = []
    val_preds = np.zeros(len(x_va), dtype=np.float64)
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        perm = rs.permutation(len(x_tr))
        loss_sum = 0.0
        for start in range(0, len(perm), batch_size):
            idx = perm[start : start + batch_size]
            xb = torch.from_numpy(x_tr[idx])
            xb = xb * (1.0 + 0.1 * torch.randn(len(idx), 1, 1))
            xb = torch.roll(xb, int(rs.randint(-10, 11)), dims=-1)
            loss = F.smooth_l1_loss(model(xb), torch.from_numpy(y_tr[idx]), beta=beta)
            opt.zero_grad()
            loss.backward()
            opt.step()
            scheduler.step()
            loss_sum += float(loss.item()) * len(idx)

        val_preds = predict_single_lead(model, x_va)
        history.append(
            {
                "epoch": ep + 1,
                "train_loss": loss_sum / len(x_tr),
                "val_mae": float(np.mean(np.abs(val_preds - y_va))),
                "val_r": float(np.corrcoef(val_preds, y_va)[0, 1]),
                "seconds": time.time() - t0,
            }
        )
    model.eval()
    return model, history, val_preds
