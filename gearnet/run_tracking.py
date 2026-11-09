"""Per-run progress + periodic ckpt utilities shared by the ablation scripts."""
from __future__ import annotations

import glob
import json
import os
import re
import time
from typing import Any, Dict, Optional


def _atomic_write_json(path: str, obj: Dict[str, Any]) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fout:
        json.dump(obj, fout, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def init_progress(
    progress_path: str,
    *,
    run_name: Optional[str],
    config_path: Optional[str],
    save_dir: str,
    total_epochs: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    os.makedirs(os.path.dirname(progress_path) or ".", exist_ok=True)
    now = time.time()
    progress: Dict[str, Any] = {
        "run_name": run_name,
        "config_path": config_path,
        "save_dir": save_dir,
        "pid": os.getpid(),
        "started_at": now,
        "started_at_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now)),
        "updated_at": now,
        "status": "running",
        "total_epochs": int(total_epochs),
        "epoch": 0,
        "best_valid_auroc": None,
        "best_epoch": None,
        "early_stop_counter": 0,
        "elapsed_seconds": 0.0,
        "seconds_per_epoch_ema": None,
        "eta_seconds": None,
        "last_ckpt": None,
        "train": None,
        "valid": None,
        "test": None,
        "error": None,
    }
    if extra:
        progress.update(extra)
    _atomic_write_json(progress_path, progress)
    return progress


def _cast_metrics(m: Optional[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    if m is None:
        return None
    out: Dict[str, float] = {}
    for k, v in m.items():
        if isinstance(v, (int, float)):
            out[k] = float(v)
        else:
            out[k] = v
    return out


def update_progress(
    progress_path: str,
    progress: Dict[str, Any],
    *,
    epoch: int,
    train_metrics: Optional[Dict[str, Any]],
    valid_metrics: Optional[Dict[str, Any]],
    best_valid_auroc: Optional[float],
    best_epoch: Optional[int],
    early_stop_counter: int,
    last_ckpt: Optional[str],
) -> None:
    now = time.time()
    elapsed = now - progress["started_at"]
    # EMA over seconds-per-epoch so a single slow epoch doesn't dominate the ETA.
    sec_per_epoch = elapsed / max(1, epoch)
    prev = progress.get("seconds_per_epoch_ema")
    ema = sec_per_epoch if prev is None else 0.7 * prev + 0.3 * sec_per_epoch
    remaining = max(0, progress["total_epochs"] - epoch)
    progress.update(
        {
            "updated_at": now,
            "epoch": int(epoch),
            "train": _cast_metrics(train_metrics),
            "valid": _cast_metrics(valid_metrics),
            "best_valid_auroc": (float(best_valid_auroc) if best_valid_auroc is not None else None),
            "best_epoch": (int(best_epoch) if best_epoch is not None else None),
            "early_stop_counter": int(early_stop_counter),
            "elapsed_seconds": float(elapsed),
            "seconds_per_epoch_ema": float(ema),
            "eta_seconds": float(ema * remaining),
            "last_ckpt": last_ckpt,
        }
    )
    _atomic_write_json(progress_path, progress)


def finalize_progress(
    progress_path: str,
    progress: Dict[str, Any],
    *,
    status: str,
    test_metrics: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    progress["status"] = status
    progress["updated_at"] = time.time()
    progress["finished_at"] = progress["updated_at"]
    if test_metrics is not None:
        progress["test"] = _cast_metrics(test_metrics)
    if error is not None:
        progress["error"] = error
    _atomic_write_json(progress_path, progress)


_EPOCH_RE = re.compile(r"epoch_(\d+)\.pt$")


def prune_periodic_ckpts(ckpt_dir: str, keep_last: int) -> None:
    """Keep only the last `keep_last` periodic ckpts (epoch_NNNN.pt).

    The `student_best.pt` file is never touched.
    """
    if keep_last <= 0:
        return
    files = []
    for p in glob.glob(os.path.join(ckpt_dir, "epoch_*.pt")):
        m = _EPOCH_RE.search(os.path.basename(p))
        if m:
            files.append((int(m.group(1)), p))
    files.sort(key=lambda t: t[0])
    excess = len(files) - keep_last
    for _, path in files[:max(0, excess)]:
        try:
            os.remove(path)
        except OSError:
            pass


def save_periodic_ckpt(model_state_dict, ckpt_dir: str, epoch: int, keep_last: int) -> str:
    import torch

    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, f"epoch_{epoch:04d}.pt")
    tmp = f"{path}.tmp"
    torch.save(model_state_dict, tmp)
    os.replace(tmp, path)
    prune_periodic_ckpts(ckpt_dir, keep_last)
    return path