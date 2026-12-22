#!/usr/bin/env python3
"""Train the 24 single-lead ECG age models (12 CNN + 12 ResNet) and 3 Lead II interval
positive-control CNNs on PTB-XL development folds 1-8 (validated on fold 9).

Run names:
  - Age models: age_{II,V5}_{all,healthy}_s{0,1,2}  (trained for both CNN and ResNet)
  - Controls:   ctrl_PR_Int_Global_II, ctrl_QRS_Dur_Global_II, ctrl_QT_Int_Global_II (CNN)

Examples:
  python scripts/02_train_models/train_single_lead_models.py --arch CNN --run age_II_all_s0
  python scripts/02_train_models/train_single_lead_models.py --all --threads 4
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ecg_age_state.beat_extraction import LEADS
from ecg_age_state.cohorts import load_ptbxl_metadata
from ecg_age_state.models import POSITIVE_CONTROL_NAMES, train_single_lead_model
from ecg_age_state.paths import CACHE_ROOT, PTBXL_PLUS_ROOT, PTBXL_ROOT, SINGLE_LEAD_MODELS_ROOT


def all_age_runs() -> list[str]:
    return [f"age_{lead}_{pop}_s{s}" for lead in ("II", "V5") for pop in ("all", "healthy") for s in (0, 1, 2)]


def parse_run_spec(run_name: str) -> dict[str, object]:
    if run_name.startswith("age_"):
        _, lead, pop, seed_str = run_name.split("_")
        return {"target": "age", "lead": lead, "train": pop, "seed": int(seed_str[1:])}
    if run_name.startswith("ctrl_"):
        target, lead = run_name[5:].rsplit("_", 1)
        return {"target": target, "lead": lead, "train": "all", "seed": 0}
    raise ValueError(f"Unrecognized run name: {run_name}")


def train_one(
    arch: str,
    run_name: str,
    ptbxl_root: Path,
    ptbxl_plus_root: Path,
    beats_dir: Path,
    models_root: Path,
    threads: int,
    epochs: int,
) -> None:
    spec = parse_run_spec(run_name)
    out_dir = models_root / arch.lower() / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_ptbxl_metadata(ptbxl_root, folds=tuple(range(1, 10)))
    info = np.load(beats_dir / "beats250_info.npz")
    beats_all = np.load(beats_dir / "beats250.npy", mmap_mode="r")
    id_to_pos = {int(eid): idx for idx, eid in enumerate(info["ecg_id"])}
    pos = np.array([id_to_pos[int(eid)] for eid in df.index])
    ok_beat = info["ok"][pos].astype(bool)

    if spec["target"] == "age":
        y = df["age"].to_numpy(dtype=np.float32)
    else:
        col = str(spec["target"])
        plus = pd.read_csv(ptbxl_plus_root / "features/12sl_features.csv", index_col="ecg_id", usecols=["ecg_id", col])
        y = plus[col].reindex(df.index).to_numpy(dtype=np.float32)

    fold = df["strat_fold"].to_numpy()
    usable = ok_beat & np.isfinite(y)
    train_mask = usable & (fold <= 8)
    if spec["train"] == "healthy":
        train_mask &= df["healthy"].to_numpy(dtype=bool)
    val_mask = usable & (fold == 9)

    lead_idx = LEADS.index(str(spec["lead"]))
    x_lead = np.asarray(beats_all[pos, lead_idx : lead_idx + 1, :], dtype=np.float32)
    tr_idx = np.where(train_mask)[0]
    va_idx = np.where(val_mask)[0]

    started = datetime.now(timezone.utc).isoformat()
    model, history, val_preds = train_single_lead_model(
        x_lead[tr_idx],
        y[tr_idx],
        x_lead[va_idx],
        y[va_idx],
        arch=arch,
        seed=int(spec["seed"]),
        epochs=epochs,
        threads=threads,
    )
    torch.save(model.state_dict(), out_dir / "model.pt")
    pd.DataFrame(history).to_csv(out_dir / "train_log.csv", index=False)
    np.savez_compressed(
        out_dir / "predictions_fold9.npz",
        ecg_id=df.index.to_numpy()[va_idx],
        pred=val_preds,
        target=y[va_idx],
    )
    summary = {
        "arch": arch,
        "run": run_name,
        **spec,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "target_mean": float(y[tr_idx].mean()),
        "target_sd": float(y[tr_idx].std()),
        "fold9_MAE": history[-1]["val_mae"],
        "fold9_r": history[-1]["val_r"],
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{arch} {run_name}] n_train={len(tr_idx)} fold9 MAE={summary['fold9_MAE']:.2f} r={summary['fold9_r']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", choices=("CNN", "ResNet"), default="CNN")
    ap.add_argument("--run", help="Single run name (e.g., age_II_all_s0 or ctrl_QT_Int_Global_II).")
    ap.add_argument("--all", action="store_true", help="Train all 24 age models + 3 control CNNs sequentially.")
    ap.add_argument("--ptbxl-root", type=Path, default=PTBXL_ROOT)
    ap.add_argument("--ptbxl-plus-root", type=Path, default=PTBXL_PLUS_ROOT)
    ap.add_argument("--beats-dir", type=Path, default=CACHE_ROOT / "ptbxl_beats")
    ap.add_argument("--models-root", type=Path, default=SINGLE_LEAD_MODELS_ROOT)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    if args.all:
        jobs = [("CNN", r) for r in all_age_runs() + POSITIVE_CONTROL_NAMES] + [("ResNet", r) for r in all_age_runs()]
    elif args.run:
        jobs = [(args.arch, args.run)]
    else:
        ap.error("Specify either --run NAME or --all.")

    for arch, run_name in jobs:
        train_one(arch, run_name, args.ptbxl_root, args.ptbxl_plus_root, args.beats_dir, args.models_root, args.threads, args.epochs)


if __name__ == "__main__":
    main()
