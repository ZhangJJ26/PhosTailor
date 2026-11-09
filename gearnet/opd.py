"""OPD-inspired closed-loop distillation utilities.

This module implements a strictly-optional extension activated by
``--use_opd_like``. When disabled the caller path must remain identical to
the pre-existing training flow.

Closed-loop schedule (per refinement round r, after warmup):
  1. Student S_r drives hard-example mining on the train set.
  2. Adaptive teacher T_r is updated on the mined hard cases under three
     constraints:
       L_teacher = L_hard_label
                 + lambda_anchor * L_anchor(T_r, T0; replay)
                 + lambda_replay * L_general(T_r; replay).
  3. T_r regenerates teacher logits/features for the hard cases only and
     overwrites those entries in the shared teacher cache. Every touched
     entry gets a ``refinement_round`` / ``teacher_version`` marker so
     later readers can detect the change.
  4. The student's subsequent training reads the refreshed cache.

Design goals:
  * The frozen anchor teacher T0 is never mutated. It is placed in eval
    mode with ``requires_grad=False`` at construction time and stays that
    way for the entire run.
  * T_r defaults to updating only LoRA / adapter / fusion / prediction
    head modules. Full-parameter teacher fine-tuning is intentionally
    opt-in via the trainable-module keyword list.
  * Validation and test samples never enter mining, adaptation, replay,
    or cache refresh — the caller is responsible for passing only the
    train dataset here.
  * The module is intentionally trainer-agnostic: it exposes small pure
    helpers (``build_adaptive_teacher``, ``adapt_teacher``,
    ``refresh_teacher_cache_for_hard_ids``, checkpoint I/O) so the main
    training script can compose them without duplicating training logic.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class OPDConfig:
    """Runtime knobs for the closed-loop OPD path."""

    use_opd_like: bool = False
    warmup_epochs: int = 3
    interval: int = 2
    teacher_steps: int = 50
    teacher_lr: float = 1e-4
    hard_ratio: float = 0.1
    min_hard_samples: int = 256
    hard_weight: float = 3.0
    lambda_anchor: float = 1.0
    lambda_replay: float = 0.5
    anchor_temperature: float = 2.0
    anchor_feature_cosine: bool = True
    replay_batch_size: int = 16
    grad_clip: float = 1.0
    trainable_modules: str = "lora,adapter,fusion,substrate_pre_window_fuse,classifier"
    refresh_all_target_cache: bool = False

    def keyword_list(self) -> List[str]:
        return [t.strip() for t in (self.trainable_modules or "").split(",") if t.strip()]


# ---------------------------------------------------------------------------
# Adaptive teacher construction & trainable-module bookkeeping
# ---------------------------------------------------------------------------


@dataclass
class TrainableSummary:
    matched_names: List[str] = field(default_factory=list)
    unmatched_prefixes_used: List[str] = field(default_factory=list)
    trainable_count: int = 0
    total_count: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "matched_param_count": len(self.matched_names),
            "trainable_params": int(self.trainable_count),
            "total_params": int(self.total_count),
            "trainable_fraction": (
                float(self.trainable_count) / float(self.total_count)
                if self.total_count > 0
                else 0.0
            ),
            "matched_names_sample": self.matched_names[:20],
            "fallback_prefixes": self.unmatched_prefixes_used,
        }


def _freeze_all(model: torch.nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def mark_trainable_modules(
    model: torch.nn.Module,
    keywords: Sequence[str],
    fallback_keywords: Sequence[str] = ("fusion", "classifier"),
    verbose: bool = True,
) -> TrainableSummary:
    """Enable ``requires_grad`` only on parameters whose FQN contains one of
    ``keywords`` (case-insensitive substring match). If the intersection is
    empty (e.g. the model has no LoRA layers because tuning=full) fall back
    to a minimal safe set (fusion + prediction head)."""

    _freeze_all(model)
    kws = [k.lower() for k in keywords if k]
    matched: List[str] = []
    for name, p in model.named_parameters():
        low = name.lower()
        if any(k in low for k in kws):
            p.requires_grad_(True)
            matched.append(name)

    used_fallback: List[str] = []
    if not matched:
        used_fallback = [k for k in fallback_keywords if k]
        for name, p in model.named_parameters():
            low = name.lower()
            if any(k.lower() in low for k in used_fallback):
                p.requires_grad_(True)
                matched.append(name)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    summary = TrainableSummary(
        matched_names=matched,
        unmatched_prefixes_used=used_fallback,
        trainable_count=trainable,
        total_count=total,
    )
    if verbose:
        print(
            f"[OPD][TrainableModules] keywords={list(kws)} "
            f"fallback={used_fallback} matched={len(matched)} "
            f"trainable={trainable:,}/{total:,} "
            f"({100.0 * trainable / max(1, total):.2f}%)"
        )
        for n in matched[:8]:
            print(f"[OPD][TrainableModules]  - {n}")
        if len(matched) > 8:
            print(f"[OPD][TrainableModules]  ... (+{len(matched) - 8} more)")
    return summary


def build_adaptive_teacher(
    anchor_teacher: torch.nn.Module,
    cfg: OPDConfig,
    verbose: bool = True,
) -> Tuple[torch.nn.Module, torch.nn.Module, TrainableSummary]:
    """Return ``(T0_frozen, Tr_adaptive, trainable_summary)``.

    ``anchor_teacher`` is put into eval mode with all params frozen and
    reused as T0 (no additional copy is made — the caller is expected to
    keep a reference to the loaded teacher model). A deepcopy is produced
    for Tr so that its updates never leak into T0.
    """

    _freeze_all(anchor_teacher)
    anchor_teacher.eval()
    adaptive_teacher = copy.deepcopy(anchor_teacher)
    summary = mark_trainable_modules(
        adaptive_teacher, cfg.keyword_list(), verbose=verbose,
    )
    return anchor_teacher, adaptive_teacher, summary


def build_teacher_optimizer(
    adaptive_teacher: torch.nn.Module,
    lr: float,
) -> Optional[torch.optim.Optimizer]:
    params = [p for p in adaptive_teacher.parameters() if p.requires_grad]
    if not params:
        return None
    return torch.optim.Adam(params, lr=lr)


# ---------------------------------------------------------------------------
# Teacher adaptation step
# ---------------------------------------------------------------------------


def _move_to_device(obj: Any, device: str):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_device(v, device) for v in obj]
    return obj


def _extract_teacher_view(batch: Dict[str, Any]) -> Dict[str, Any]:
    return batch.get("teacher_inputs", batch)


def _pick_replay_indices(total: int, k: int, generator: torch.Generator) -> List[int]:
    if total <= 0 or k <= 0:
        return []
    k = min(int(k), total)
    return torch.randperm(total, generator=generator)[:k].tolist()


def _cache_replay_loader(
    dataset,
    collate_fn,
    batch_size: int,
    seed_offset: int,
    round_id: int,
) -> Optional[Iterable[Dict[str, Any]]]:
    """A single replay batch drawn from the (train) TeacherPTM dataset."""
    if len(dataset) == 0:
        return None
    gen = torch.Generator()
    gen.manual_seed(int(1_000_003 * round_id + seed_offset) & 0x7FFFFFFF)
    idxs = _pick_replay_indices(len(dataset), batch_size, gen)
    if not idxs:
        return None
    subset = Subset(dataset, idxs)
    return DataLoader(subset, batch_size=len(idxs), shuffle=False, collate_fn=collate_fn)


def _one_batch(loader: Iterable[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for b in loader:
        return b
    return None


def _cos_sim_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_n = F.normalize(a, p=2, dim=-1)
    b_n = F.normalize(b, p=2, dim=-1)
    return 1.0 - (a_n * b_n).sum(dim=-1).mean()


def _kd_bce_soft(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    t = max(1e-6, float(temperature))
    return F.binary_cross_entropy_with_logits(
        student_logits / t,
        torch.sigmoid(teacher_logits / t),
    ) * (t ** 2)


@dataclass
class AdaptStepMetrics:
    round_id: int = 0
    steps_run: int = 0
    hard_loss_avg: float = 0.0
    replay_loss_avg: float = 0.0
    anchor_logit_loss_avg: float = 0.0
    anchor_feat_loss_avg: float = 0.0
    total_loss_avg: float = 0.0
    hard_batch_count: int = 0
    replay_batch_count: int = 0

    def as_dict(self) -> Dict[str, float]:
        return {
            "opd/round_id": int(self.round_id),
            "opd/teacher_steps_run": int(self.steps_run),
            "opd/teacher_hard_loss": float(self.hard_loss_avg),
            "opd/teacher_replay_loss": float(self.replay_loss_avg),
            "opd/teacher_anchor_logit_loss": float(self.anchor_logit_loss_avg),
            "opd/teacher_anchor_feat_loss": float(self.anchor_feat_loss_avg),
            "opd/teacher_total_loss": float(self.total_loss_avg),
            "opd/teacher_hard_batches": int(self.hard_batch_count),
            "opd/teacher_replay_batches": int(self.replay_batch_count),
        }


def adapt_teacher(
    adaptive_teacher: torch.nn.Module,
    anchor_teacher: torch.nn.Module,
    teacher_optimizer: torch.optim.Optimizer,
    hard_loader: Iterable[Dict[str, Any]],
    replay_dataset,
    replay_collate_fn,
    cfg: OPDConfig,
    device: str,
    round_id: int,
    grad_clip: Optional[float] = None,
) -> AdaptStepMetrics:
    """One round of teacher adaptation on ``hard_loader``.

    ``hard_loader`` MUST yield teacher-view batches (i.e. produced by a
    dataset whose collate function returns ``teacher_inputs``). The
    replay batches are freshly resampled from ``replay_dataset`` for each
    optimizer step — this is cheap because replay batch size is small.
    """

    anchor_teacher.eval()
    adaptive_teacher.train()

    max_steps = max(1, int(cfg.teacher_steps))
    steps = 0
    sum_hard = 0.0
    sum_replay = 0.0
    sum_anchor_logit = 0.0
    sum_anchor_feat = 0.0
    sum_total = 0.0
    hard_batch_count = 0
    replay_batch_count = 0

    clip = cfg.grad_clip if grad_clip is None else grad_clip

    hard_iter = iter(hard_loader)
    while steps < max_steps:
        try:
            hard_batch = next(hard_iter)
        except StopIteration:
            # Re-seed for another sweep if teacher_steps > len(hard_loader).
            hard_iter = iter(hard_loader)
            try:
                hard_batch = next(hard_iter)
            except StopIteration:
                break

        hard_batch = _move_to_device(hard_batch, device)
        teacher_batch = _extract_teacher_view(hard_batch)
        if "label" not in hard_batch:
            continue
        labels = hard_batch["label"].to(device).float()

        # L_hard_label — Tr's BCE on mined hard cases.
        out_hard = adaptive_teacher(teacher_batch)
        hard_logits = out_hard["logits"]
        if hard_logits.shape != labels.shape:
            if hard_logits.numel() == labels.numel():
                labels_v = labels.view_as(hard_logits)
            else:
                continue
        else:
            labels_v = labels
        hard_loss = F.binary_cross_entropy_with_logits(hard_logits, labels_v)
        hard_batch_count += 1

        # Replay: draw one fresh batch from the general train pool.
        replay_loss_val = torch.zeros((), device=device)
        anchor_logit_val = torch.zeros((), device=device)
        anchor_feat_val = torch.zeros((), device=device)
        replay_loader = _cache_replay_loader(
            replay_dataset,
            replay_collate_fn,
            batch_size=max(1, int(cfg.replay_batch_size)),
            seed_offset=steps,
            round_id=round_id,
        )
        if replay_loader is not None:
            replay_batch = _one_batch(replay_loader)
            if replay_batch is not None:
                replay_batch = _move_to_device(replay_batch, device)
                replay_teacher = _extract_teacher_view(replay_batch)
                replay_labels = replay_batch["label"].to(device).float()

                out_replay = adaptive_teacher(replay_teacher)
                r_logits = out_replay["logits"]
                r_feature = out_replay["feature"]
                if r_logits.shape != replay_labels.shape:
                    if r_logits.numel() == replay_labels.numel():
                        replay_labels = replay_labels.view_as(r_logits)
                replay_loss_val = F.binary_cross_entropy_with_logits(r_logits, replay_labels)

                # Anchor supervision from frozen T0 on the same replay batch.
                with torch.no_grad():
                    out_anchor = anchor_teacher(replay_teacher)
                anchor_logit_val = _kd_bce_soft(
                    r_logits, out_anchor["logits"].detach(),
                    temperature=cfg.anchor_temperature,
                )
                if cfg.anchor_feature_cosine:
                    anchor_feat_val = _cos_sim_loss(
                        r_feature, out_anchor["feature"].detach(),
                    )
                replay_batch_count += 1

        total = (
            hard_loss
            + cfg.lambda_anchor * (anchor_logit_val + anchor_feat_val)
            + cfg.lambda_replay * replay_loss_val
        )

        teacher_optimizer.zero_grad(set_to_none=True)
        total.backward()
        if clip and clip > 0:
            trainable_params = [p for p in adaptive_teacher.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=clip)
        teacher_optimizer.step()

        steps += 1
        sum_hard += float(hard_loss.item())
        sum_replay += float(replay_loss_val.item()) if isinstance(replay_loss_val, torch.Tensor) else 0.0
        sum_anchor_logit += float(anchor_logit_val.item()) if isinstance(anchor_logit_val, torch.Tensor) else 0.0
        sum_anchor_feat += float(anchor_feat_val.item()) if isinstance(anchor_feat_val, torch.Tensor) else 0.0
        sum_total += float(total.item())

    adaptive_teacher.eval()
    n = max(1, steps)
    return AdaptStepMetrics(
        round_id=round_id,
        steps_run=steps,
        hard_loss_avg=sum_hard / n,
        replay_loss_avg=sum_replay / n,
        anchor_logit_loss_avg=sum_anchor_logit / n,
        anchor_feat_loss_avg=sum_anchor_feat / n,
        total_loss_avg=sum_total / n,
        hard_batch_count=hard_batch_count,
        replay_batch_count=replay_batch_count,
    )


# ---------------------------------------------------------------------------
# Cache refresh
# ---------------------------------------------------------------------------


@torch.no_grad()
def refresh_teacher_cache_for_hard_ids(
    adaptive_teacher: torch.nn.Module,
    dataset,
    collate_fn,
    hard_ids: Iterable[str],
    teacher_cache: Optional[Dict[str, Dict[str, torch.Tensor]]],
    device: str,
    round_id: int,
    teacher_version: str,
    batch_size: int = 8,
    num_workers: int = 0,
) -> Tuple[Dict[str, Dict[str, torch.Tensor]], int]:
    """Recompute Tr's logits/features for the given hard-case sample ids
    and overwrite matching entries in ``teacher_cache`` in-place.

    Each written entry records ``refinement_round`` and
    ``teacher_version`` so downstream readers / tests can detect the
    refresh even when the tensor values happen to remain numerically
    close (e.g. after a very tiny update).

    Returns the (possibly created) ``teacher_cache`` dict and the number
    of entries that were actually refreshed.
    """
    if teacher_cache is None:
        teacher_cache = {}

    hard_ids = list(hard_ids)
    if not hard_ids:
        return teacher_cache, 0

    sid_to_index: Dict[str, int] = {}
    for i in range(len(dataset)):
        item = dataset[i]
        sid = item.get("sample_id", item.get("id"))
        sid_to_index[sid] = i
    subset_indices = [sid_to_index[sid] for sid in hard_ids if sid in sid_to_index]
    if not subset_indices:
        return teacher_cache, 0

    subset = Subset(dataset, subset_indices)
    loader = DataLoader(
        subset,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=max(0, int(num_workers)),
    )
    adaptive_teacher.eval()
    n_written = 0
    for batch in loader:
        batch = _move_to_device(batch, device)
        teacher_batch = _extract_teacher_view(batch)
        out = adaptive_teacher(teacher_batch)
        feats = out["feature"].detach().cpu()
        logits = out["logits"].detach().cpu()
        sample_ids = batch.get("sample_id", batch.get("id", []))
        for i, sid in enumerate(sample_ids):
            teacher_cache[sid] = {
                "feature": feats[i],
                "logits": logits[i],
                "refinement_round": int(round_id),
                "teacher_version": str(teacher_version),
            }
            n_written += 1
    return teacher_cache, n_written


# ---------------------------------------------------------------------------
# Disagreement telemetry (used only for logging deltas)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_teacher_student_disagreement(
    student_model: torch.nn.Module,
    teacher_cache: Dict[str, Dict[str, torch.Tensor]],
    dataset,
    collate_fn,
    sample_ids: Iterable[str],
    device: str,
    batch_size: int = 32,
) -> float:
    """|sigmoid(t_logit) - sigmoid(s_logit)| averaged over the given ids."""
    sample_ids = list(sample_ids)
    if not sample_ids or teacher_cache is None:
        return 0.0
    sid_to_index: Dict[str, int] = {}
    for i in range(len(dataset)):
        item = dataset[i]
        sid = item.get("sample_id", item.get("id"))
        sid_to_index[sid] = i
    idxs = [sid_to_index[s] for s in sample_ids if s in sid_to_index]
    if not idxs:
        return 0.0
    student_model.eval()
    loader = DataLoader(
        Subset(dataset, idxs),
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        collate_fn=collate_fn,
    )
    total_abs = 0.0
    total_n = 0
    for batch in loader:
        batch = _move_to_device(batch, device)
        student_batch = batch.get("student_inputs", batch)
        out = student_model(student_batch)
        s_prob = torch.sigmoid(out["logits"].view(-1)).detach().cpu()
        sids = batch.get("sample_id", batch.get("id", []))
        for i, sid in enumerate(sids):
            entry = teacher_cache.get(sid)
            if entry is None:
                continue
            t_prob = torch.sigmoid(entry["logits"].view(-1)[0])
            total_abs += float(abs(float(t_prob) - float(s_prob[i].item())))
            total_n += 1
    return total_abs / max(1, total_n)


# ---------------------------------------------------------------------------
# Checkpoint I/O
# ---------------------------------------------------------------------------


def build_opd_checkpoint(
    *,
    adaptive_teacher: torch.nn.Module,
    teacher_optimizer: Optional[torch.optim.Optimizer],
    round_id: int,
    teacher_version: str,
    hard_ids_history: List[List[str]],
    last_hard_ids: List[str],
    cfg: OPDConfig,
    cache_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "adaptive_teacher_state_dict": adaptive_teacher.state_dict(),
        "teacher_optimizer_state_dict": (
            teacher_optimizer.state_dict() if teacher_optimizer is not None else None
        ),
        "round_id": int(round_id),
        "teacher_version": str(teacher_version),
        "hard_ids_history": [list(h) for h in hard_ids_history],
        "last_hard_ids": list(last_hard_ids),
        "cfg": {
            "use_opd_like": bool(cfg.use_opd_like),
            "warmup_epochs": int(cfg.warmup_epochs),
            "interval": int(cfg.interval),
            "teacher_steps": int(cfg.teacher_steps),
            "teacher_lr": float(cfg.teacher_lr),
            "hard_ratio": float(cfg.hard_ratio),
            "min_hard_samples": int(cfg.min_hard_samples),
            "hard_weight": float(cfg.hard_weight),
            "lambda_anchor": float(cfg.lambda_anchor),
            "lambda_replay": float(cfg.lambda_replay),
            "anchor_temperature": float(cfg.anchor_temperature),
            "replay_batch_size": int(cfg.replay_batch_size),
            "trainable_modules": cfg.trainable_modules,
            "refresh_all_target_cache": bool(cfg.refresh_all_target_cache),
        },
        "cache_meta": dict(cache_meta or {}),
    }


def save_opd_checkpoint(state: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_opd_checkpoint(
    path: str,
    adaptive_teacher: torch.nn.Module,
    teacher_optimizer: Optional[torch.optim.Optimizer],
    map_location: Any = "cpu",
) -> Dict[str, Any]:
    """Restore Tr + optimizer state and return the raw dict so the caller
    can also restore round_id / hard-ids state."""
    state = torch.load(path, map_location=map_location)
    if "adaptive_teacher_state_dict" in state:
        adaptive_teacher.load_state_dict(state["adaptive_teacher_state_dict"], strict=False)
    if (
        teacher_optimizer is not None
        and state.get("teacher_optimizer_state_dict") is not None
    ):
        try:
            teacher_optimizer.load_state_dict(state["teacher_optimizer_state_dict"])
        except Exception as e:  # noqa: BLE001
            print(f"[OPD][Checkpoint][WARN] failed to load teacher optimizer state: {e}")
    return state


# ---------------------------------------------------------------------------
# Public API used by finetune.py
# ---------------------------------------------------------------------------


def opd_config_from_args(args) -> OPDConfig:
    return OPDConfig(
        use_opd_like=bool(getattr(args, "use_opd_like", False)),
        warmup_epochs=int(getattr(args, "opd_warmup_epochs", 3)),
        interval=int(getattr(args, "opd_interval", 2)),
        teacher_steps=int(getattr(args, "opd_teacher_steps", 50)),
        teacher_lr=float(getattr(args, "opd_teacher_lr", 1e-4)),
        hard_ratio=float(getattr(args, "opd_hard_ratio", 0.1)),
        min_hard_samples=int(getattr(args, "opd_min_hard_samples", 256)),
        hard_weight=float(getattr(args, "opd_hard_weight", 3.0)),
        lambda_anchor=float(getattr(args, "opd_lambda_anchor", 1.0)),
        lambda_replay=float(getattr(args, "opd_lambda_replay", 0.5)),
        anchor_temperature=float(getattr(args, "opd_anchor_temperature", 2.0)),
        replay_batch_size=int(getattr(args, "opd_replay_batch_size", 16)),
        trainable_modules=str(
            getattr(args, "opd_trainable_modules",
                    "lora,adapter,fusion,substrate_pre_window_fuse,classifier")
        ),
        refresh_all_target_cache=bool(getattr(args, "opd_refresh_all_target_cache", False)),
    )