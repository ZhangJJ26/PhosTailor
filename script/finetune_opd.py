import argparse
import atexit
import csv
import importlib
import importlib.util
import json
import math
import os
import sys
import time
from typing import Dict, Optional

import torch
import yaml
from types import SimpleNamespace
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gearnet.dataset import DualViewPhosDataset, StudentPhosDataset, collate_dual_view, collate_student
from gearnet.model import DistillationLoss, StudentModel, TeacherModel
from gearnet.opd import (
    OPDConfig,
    adapt_teacher,
    build_adaptive_teacher,
    build_opd_checkpoint,
    build_teacher_optimizer,
    compute_teacher_student_disagreement,
    load_opd_checkpoint,
    opd_config_from_args,
    refresh_teacher_cache_for_hard_ids,
    save_opd_checkpoint,
)
from gearnet.task import run_epoch
from gearnet.run_tracking import (
    finalize_progress,
    init_progress,
    save_periodic_ckpt,
    update_progress,
)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def parse_args():
    p = argparse.ArgumentParser(description="Student distillation training (plain PyTorch)")
    p.add_argument("--config", default="config/student.yaml")
    p.add_argument("--train_csv")
    p.add_argument("--valid_csv")
    p.add_argument("--test_csv")
    p.add_argument("--protein_dir")
    p.add_argument("--teacher_cache")
    p.add_argument("--teacher_mode", choices=["offline", "online", "hybrid"], default="offline")
    p.add_argument("--teacher_checkpoint", default=None, help="Path to teacher checkpoint for online/hybrid KD")
    p.add_argument("--teacher_checkpoint_strict", dest="teacher_checkpoint_strict", action="store_true")
    p.add_argument("--teacher_checkpoint_non_strict", dest="teacher_checkpoint_strict", action="store_false")
    p.set_defaults(teacher_checkpoint_strict=True)
    p.add_argument(
        "--teacher_plm_model_name",
        default="facebook/esm2_t33_650M_UR50D",
        help="Teacher PLM model name (used only when teacher checkpoint indicates PLM encoder)",
    )
    p.add_argument(
        "--teacher_structure_encoder_type",
        choices=["gvp", "gcn", "gat", "rgcn"],
        default=None,
        help="Optional override for teacher structure encoder type; default is inferred from checkpoint",
    )
    p.add_argument("--teacher_substrate_sequence_encoder_type", choices=["simple", "plm", "compass-ptm"], default=None)
    p.add_argument("--teacher_compass_ptm_module_path", default=None)
    p.add_argument("--teacher_compass_ptm_checkpoint", default=None)
    p.add_argument("--teacher_compass_ptm_model_checkpoint", default="facebook/esm2_t6_8M_UR50D")
    p.add_argument("--teacher_compass_ptm_mode", default="lora")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_seq_len", type=int, default=1022)
    p.add_argument("--kinase_max_seq_len", type=int, default=1020)
    p.add_argument("--kinase_truncation_strategy", choices=["head", "functional"], default="head")
    p.add_argument("--kinase_functional_window", type=int, default=96)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--early_stop_patience", type=int, default=0, help="Stop if no valid AUROC improvement for N epochs (0=disabled)")
    p.add_argument("--early_stop_min_delta", type=float, default=0.0, help="Minimum AUROC gain to reset early-stop counter")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--sequence_encoder_type", choices=["simple", "plm"], default="simple")
    p.add_argument("--plm_model_name", default="facebook/esm2_t6_8M_UR50D",
                   help="HuggingFace hub id (online) or local directory path (offline) of the student ESM model")
    p.add_argument("--plm_source", choices=["online", "offline"], default="online",
                   help="online: download PLM weights from HuggingFace Hub; "
                        "offline: load from a local directory (all *_plm_model_name / "
                        "compass_ptm_model_checkpoint entries must be existing paths)")
    p.add_argument("--teacher_plm_tuning_method", choices=["adapter", "lora", "full"], default="lora")
    p.add_argument("--plm_tuning_method", choices=["adapter", "lora", "full"], default="adapter")
    p.add_argument("--plm_adapter_rank", type=int, default=32)
    p.add_argument("--freeze_plm_backbone", dest="freeze_plm_backbone", action="store_true")
    p.add_argument("--no_freeze_plm_backbone", dest="freeze_plm_backbone", action="store_false")
    p.set_defaults(freeze_plm_backbone=True)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--loss_opt", type=str, default="all")
    p.add_argument("--feature_loss", choices=["cosine", "mse", "cosine_mse", "none"], default="cosine")
    p.add_argument("--allow_dim_truncation", dest="allow_dim_truncation", action="store_true")
    p.add_argument("--no_allow_dim_truncation", dest="allow_dim_truncation", action="store_false")
    p.set_defaults(allow_dim_truncation=False)
    p.add_argument("--normalize_feature_for_mse", dest="normalize_feature_for_mse", action="store_true")
    p.add_argument("--no_normalize_feature_for_mse", dest="normalize_feature_for_mse", action="store_false")
    p.set_defaults(normalize_feature_for_mse=True)
    p.add_argument("--pos_weight", default=None, help="float or comma-separated per-class weights")
    p.add_argument("--use_uncertainty_weighting", dest="use_uncertainty_weighting", action="store_true")
    p.add_argument("--no_uncertainty_weighting", dest="use_uncertainty_weighting", action="store_false")
    p.set_defaults(use_uncertainty_weighting=True)
    p.add_argument("--uncertainty_temperature", type=float, default=1.0)
    p.add_argument("--uncertainty_min_weight", type=float, default=0.3)
    p.add_argument("--uncertainty_warmup_epochs", type=int, default=3)
    p.add_argument("--enable_label_aware_kd", dest="enable_label_aware_kd", action="store_true")
    p.add_argument("--no_enable_label_aware_kd", dest="enable_label_aware_kd", action="store_false")
    p.set_defaults(enable_label_aware_kd=False)
    p.add_argument("--reverse_suppression_weight", type=float, default=0.5)
    p.add_argument("--reverse_suppression_gamma", type=float, default=1.0)
    p.add_argument("--reverse_suppression_warmup_epochs", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save_dir", default="./outputs_student")
    p.add_argument("--use_tqdm", action="store_true", help="Enable tqdm progress bars")
    p.add_argument("--use_wandb", action="store_true", help="Enable Weights & Biases logging")
    p.add_argument("--wandb_project", default="sperm-site")
    p.add_argument("--wandb_entity", default=None)
    p.add_argument("--wandb_run_name", default=None)
    p.add_argument("--mixed_precision", choices=["none", "fp16", "bf16"], default="none")
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--plm_gradient_checkpointing", dest="plm_gradient_checkpointing", action="store_true")
    p.add_argument("--no_plm_gradient_checkpointing", dest="plm_gradient_checkpointing", action="store_false")
    p.set_defaults(plm_gradient_checkpointing=True)
    p.add_argument("--use_residue_hard_alignment", dest="use_residue_hard_alignment", action="store_true")
    p.add_argument("--no_use_residue_hard_alignment", dest="use_residue_hard_alignment", action="store_false")
    p.set_defaults(use_residue_hard_alignment=False)
    p.add_argument("--opd_hard_mining", action="store_true", help="Enable student-induced hard mining (offline OPD-inspired)")
    p.add_argument("--opd_start_epoch", type=int, default=1, help="Start hard mining from this epoch (1-indexed)")
    p.add_argument("--opd_mine_every_n_epoch", type=int, default=1)
    p.add_argument("--opd_topk_ratio", type=float, default=0.1)
    p.add_argument("--opd_topk_min_count", type=int, default=256)
    p.add_argument("--opd_hard_weight", type=float, default=3.0)
    p.add_argument("--opd_score_lambda_uncertainty", type=float, default=0.3)
    p.add_argument("--opd_score_lambda_hard_loss", type=float, default=0.3)
    p.add_argument("--opd_score_lambda_divergence", type=float, default=0.4)
    p.add_argument("--opd_relabel_enable", action="store_true", help="Reserved flag: relabel teacher cache for mined subset")
    p.add_argument("--opd_relabel_strategy", choices=["none", "mc_dropout"], default="none")
    p.add_argument("--opd_mc_dropout_passes", type=int, default=8)
    p.add_argument("--opd_mc_dropout_keep_feature_from", choices=["mean", "first"], default="mean")
    p.add_argument("--opd_relabel_output_cache", type=str, default=None)
    p.add_argument("--opd_relabel_write_every_epoch", action="store_true")
    p.add_argument("--opd_relabel_batch_size", type=int, default=0)
    p.add_argument("--opd_relabel_num_workers", type=int, default=0)
    p.add_argument("--opd_relabel_max_samples", type=int, default=0)
    # -----------------------------------------------------------------
    # OPD-inspired closed-loop distillation. Disabled by default; when
    # off the training path is byte-for-byte identical to the legacy
    # flow (no teacher optimizer is created, no adaptive teacher is
    # cloned, no cache entry is rewritten with a refinement marker).
    # -----------------------------------------------------------------
    p.add_argument("--use_opd_like", dest="use_opd_like", action="store_true",
                   help="Enable OPD-inspired closed-loop distillation (student→hard→adaptive teacher→cache refresh).")
    p.add_argument("--no_use_opd_like", dest="use_opd_like", action="store_false")
    p.set_defaults(use_opd_like=False)
    p.add_argument("--opd_warmup_epochs", type=int, default=3,
                   help="Only start OPD refinement rounds from this epoch (inclusive).")
    p.add_argument("--opd_interval", type=int, default=2,
                   help="Run one refinement round every N epochs (after warmup).")
    p.add_argument("--opd_teacher_steps", type=int, default=50)
    p.add_argument("--opd_teacher_lr", type=float, default=1e-4)
    p.add_argument("--opd_hard_ratio", type=float, default=0.1)
    p.add_argument("--opd_min_hard_samples", type=int, default=256)
    p.add_argument("--opd_lambda_anchor", type=float, default=1.0)
    p.add_argument("--opd_lambda_replay", type=float, default=0.5)
    p.add_argument("--opd_anchor_temperature", type=float, default=2.0)
    p.add_argument("--opd_replay_batch_size", type=int, default=16)
    p.add_argument("--opd_trainable_modules", type=str,
                   default="lora,adapter,fusion,substrate_pre_window_fuse,classifier",
                   help="Comma-separated substrings; only Tr params whose FQN matches one of them are unfrozen.")
    p.add_argument("--opd_refresh_all_target_cache", dest="opd_refresh_all_target_cache", action="store_true",
                   help="Also mirror refreshed hard-case entries back to the on-disk teacher cache file (default: keep in-memory only).")
    p.add_argument("--no_opd_refresh_all_target_cache", dest="opd_refresh_all_target_cache", action="store_false")
    p.set_defaults(opd_refresh_all_target_cache=False)
    p.add_argument("--opd_resume_state", type=str, default=None,
                   help="Optional path to a previous opd_state.pt to resume adaptive teacher/optimizer/round.")
    p.add_argument("--checkpoint_every", type=int, default=3,
                   help="Save a periodic checkpoint every N epochs (in addition to student_best.pt)")
    p.add_argument("--checkpoint_keep_last", type=int, default=3,
                   help="Number of most-recent periodic checkpoints to retain (older ones are pruned)")
    p.add_argument("--save_every_epoch", dest="save_every_epoch", action="store_true",
                   help="Save every epoch's checkpoint and keep all of them (overrides --checkpoint_every / --checkpoint_keep_last).")
    p.add_argument("--no_save_every_epoch", dest="save_every_epoch", action="store_false")
    p.set_defaults(save_every_epoch=False)
    p.add_argument("--progress_path", default=None,
                   help="Where to write the per-epoch progress JSON. Defaults to <save_dir>/../progress.json")
    p.add_argument("--eval_only", action="store_true",
                   help="Load a trained student checkpoint and evaluate test_csv without training or building the teacher.")
    p.add_argument("--eval_checkpoint", default=None,
                   help="Student checkpoint used by --eval_only. Defaults to <save_dir>/student_best.pt.")
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    cli_args = vars(args)
    merged = {}
    for key, value in cli_args.items():
        if key == "config":
            continue
        default = p.get_default(key)
        merged[key] = config.get(key, value) if value == default else value
    merged["config_path"] = args.config

    required_fields = ["train_csv", "valid_csv", "test_csv", "protein_dir"]
    if merged.get("teacher_mode") == "offline":
        required_fields.append("teacher_cache")
        if merged.get("opd_hard_mining") and merged.get("opd_relabel_enable") and merged.get("opd_relabel_strategy") == "mc_dropout":
            required_fields.append("teacher_checkpoint")
        if merged.get("use_opd_like"):
            # OPD-like closed loop needs a real teacher model to adapt in
            # offline mode; sample structure columns are required too.
            required_fields.append("teacher_checkpoint")
    if merged.get("teacher_mode") in ("online", "hybrid"):
        required_fields.append("teacher_checkpoint")
    missing = [k for k in required_fields if not merged.get(k)]
    if missing:
        raise ValueError(f"Missing required config fields: {missing}")

    return SimpleNamespace(**merged)


def _unwrap_state_dict(state):
    if isinstance(state, dict) and "state_dict" in state:
        return state["state_dict"]
    return state


def _infer_teacher_arch(state_dict: Dict[str, torch.Tensor], fallback_structure_encoder_type: Optional[str] = None) -> Dict[str, int]:
    has_plm_backbone = any(k.startswith("sequence_model.backbone.") for k in state_dict.keys())
    sequence_encoder_type = "plm" if has_plm_backbone else "simple"

    classifier_w = state_dict.get("classifier.weight")
    seq_dim = int(classifier_w.size(1)) if classifier_w is not None else 320

    struct_w = state_dict.get("structure_model.node_proj.weight")
    struct_dim = int(struct_w.size(0)) if struct_w is not None else 512

    layer_prefix = "structure_model.layers."
    rgcn_layer_indices = []
    for k in state_dict.keys():
        if not k.startswith(layer_prefix):
            continue
        parts = k.split(".")
        if len(parts) > 3 and parts[3].isdigit():
            rgcn_layer_indices.append(int(parts[3]))
    rgcn_layers = (max(rgcn_layer_indices) + 1) if rgcn_layer_indices else 2

    structure_encoder_type = fallback_structure_encoder_type
    if structure_encoder_type is None:
        if any("msg_gvp" in k for k in state_dict.keys()):
            structure_encoder_type = "gvp"
        elif any("rel_linears" in k for k in state_dict.keys()):
            structure_encoder_type = "rgcn"
        elif any(".attn." in k for k in state_dict.keys()):
            structure_encoder_type = "gat"
        else:
            structure_encoder_type = "gcn"

    return {
        "sequence_encoder_type": sequence_encoder_type,
        "seq_dim": seq_dim,
        "struct_dim": struct_dim,
        "rgcn_layers": rgcn_layers,
        "structure_encoder_type": structure_encoder_type,
    }


def _validate_teacher_checkpoint_keys(state_dict: Dict[str, torch.Tensor], strict: bool = True):
    required_prefixes = [
        "classifier.",
        "fusion.",
        "substrate_pre_window_fuse.",
        "structure_model.",
        "sequence_model.",
    ]
    missing_prefixes = [p for p in required_prefixes if not any(k.startswith(p) for k in state_dict.keys())]
    if missing_prefixes:
        msg = f"Teacher checkpoint missing critical key prefixes: {missing_prefixes}"
        if strict:
            raise ValueError(msg)
        print(f"[WARN] {msg}")


def _safe_load_teacher_checkpoint(model: TeacherModel, state_dict: Dict[str, torch.Tensor], strict: bool = True):
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing_keys = list(incompatible.missing_keys)
    unexpected_keys = list(incompatible.unexpected_keys)
    print(
        "[TeacherCheckpoint] "
        f"missing={len(missing_keys)} unexpected={len(unexpected_keys)} strict={strict}"
    )
    if missing_keys:
        print("[TeacherCheckpoint][MissingKeys] " + ", ".join(missing_keys[:20]))
    if unexpected_keys:
        print("[TeacherCheckpoint][UnexpectedKeys] " + ", ".join(unexpected_keys[:20]))
    if strict and (missing_keys or unexpected_keys):
        raise ValueError("Teacher checkpoint incompatible under strict mode; see missing/unexpected keys above.")


def _has_teacher_structure_columns(csv_path: str) -> bool:
    with open(csv_path, "r", encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        fieldnames = set(reader.fieldnames or [])
    return {"sub_structure_path", "kin_structure_path"}.issubset(fieldnames)


def _normalize_tensor(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0:
        return x
    xmin = torch.min(x)
    xmax = torch.max(x)
    return (x - xmin) / (xmax - xmin).clamp_min(1e-8)


@torch.no_grad()
def _score_train_samples_for_hard_mining(model, loader, teacher_cache, device, lam_u: float, lam_l: float, lam_d: float):
    model.eval()
    score_map = {}
    bce_none = torch.nn.BCEWithLogitsLoss(reduction="none")

    def _move_to_device(obj):
        if torch.is_tensor(obj):
            return obj.to(device)
        if isinstance(obj, dict):
            return {k: _move_to_device(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_move_to_device(v) for v in obj]
        return obj

    for batch in loader:
        batch = _move_to_device(batch)
        student_batch = batch.get("student_inputs", batch)
        out = model(student_batch)
        s_logits = out["logits"].view(-1)
        labels = batch["label"].view(-1)
        sample_ids = batch.get("sample_id", batch.get("id", []))

        s_prob = torch.sigmoid(s_logits)
        uncertainty = 1.0 - torch.abs(s_prob - 0.5) * 2.0
        hard_loss = bce_none(s_logits, labels)
        divergence = torch.zeros_like(s_prob)

        for i, sid in enumerate(sample_ids):
            if teacher_cache is not None and sid in teacher_cache:
                t_logit = teacher_cache[sid]["logits"].to(device).view(-1)[0]
                divergence[i] = torch.abs(torch.sigmoid(t_logit) - s_prob[i])

        score = (
            lam_u * _normalize_tensor(uncertainty)
            + lam_l * _normalize_tensor(hard_loss)
            + lam_d * _normalize_tensor(divergence)
        )
        for i, sid in enumerate(sample_ids):
            score_map[sid] = float(score[i].item())
    return score_map


def _select_topk_sample_ids(score_map: Dict[str, float], topk_ratio: float, topk_min_count: int):
    if not score_map:
        return set()
    items = sorted(score_map.items(), key=lambda kv: kv[1], reverse=True)
    ratio = max(0.0, min(1.0, float(topk_ratio)))
    k = max(int(math.ceil(len(items) * ratio)), int(max(0, topk_min_count)))
    k = min(k, len(items))
    return {sid for sid, _ in items[:k]}


def _collect_dataset_sample_ids(dataset):
    sample_ids = []
    for i in range(len(dataset)):
        item = dataset[i]
        sample_ids.append(item.get("sample_id", item.get("id")))
    return sample_ids


def _build_weighted_sampler_from_hard_ids(dataset, hard_ids, hard_weight: float):
    sample_ids = _collect_dataset_sample_ids(dataset)
    hard_w = max(1.0, float(hard_weight))
    weights = [hard_w if sid in hard_ids else 1.0 for sid in sample_ids]
    return WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), num_samples=len(weights), replacement=True)


def _atomic_save_cache(cache_obj, output_path: str):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    tmp_path = f"{output_path}.tmp"
    torch.save(cache_obj, tmp_path)
    os.replace(tmp_path, output_path)


def _build_mc_dropout_relabel_patch_cache(
    teacher_model: TeacherModel,
    dataset,
    collate_fn,
    hard_ids,
    device: str,
    mc_passes: int,
    keep_feature_from: str,
    relabel_batch_size: int,
    relabel_num_workers: int,
):
    sid_to_index = {}
    for i in range(len(dataset)):
        item = dataset[i]
        sid = item.get("sample_id", item.get("id"))
        sid_to_index[sid] = i
    subset_indices = [sid_to_index[sid] for sid in hard_ids if sid in sid_to_index]
    subset_ds = Subset(dataset, subset_indices)
    loader = DataLoader(
        subset_ds,
        batch_size=max(1, int(relabel_batch_size)),
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=max(0, int(relabel_num_workers)),
    )
    patch_cache = {}
    teacher_model.train()
    with torch.no_grad():
        for batch in loader:
            teacher_inputs = batch.get("teacher_inputs")
            if teacher_inputs is None:
                print("[OPD-Relabel][WARN] Missing `teacher_inputs` in relabel batch; skip current relabel batch.")
                continue
            teacher_inputs = {
                k: (v.to(device) if torch.is_tensor(v) else v)
                for k, v in teacher_inputs.items()
            }
            sample_ids = batch.get("sample_id", batch.get("id", []))
            logits_runs = []
            feature_runs = []
            for mc_idx in range(max(1, int(mc_passes))):
                out = teacher_model(teacher_inputs)
                logits_runs.append(out["logits"].detach())
                if keep_feature_from == "first":
                    if mc_idx == 0:
                        feature_runs.append(out["feature"].detach())
                else:
                    feature_runs.append(out["feature"].detach())
            logits_agg = torch.stack(logits_runs, dim=0).mean(dim=0)
            if keep_feature_from == "first":
                feature_agg = feature_runs[0]
            else:
                feature_agg = torch.stack(feature_runs, dim=0).mean(dim=0)
            for i, sid in enumerate(sample_ids):
                patch_cache[sid] = {
                    "feature": feature_agg[i].detach().cpu(),
                    "logits": logits_agg[i].detach().cpu(),
                }
    teacher_model.eval()
    return patch_cache


def _configure_plm_source(plm_source: str, plm_paths: Dict[str, Optional[str]]) -> None:
    """Set HuggingFace env vars based on --plm_source and validate PLM paths.

    - offline: refuse network calls (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1) and
      require every non-empty PLM path in `plm_paths` to be an existing local directory.
    - online: allow HuggingFace Hub downloads and treat the paths as hub ids.
    """
    if plm_source == "offline":
        bad = {k: v for k, v in plm_paths.items() if v and not os.path.isdir(v)}
        if bad:
            raise ValueError(
                "[PLM][offline] the following PLM paths must be existing local directories "
                f"when --plm_source=offline: {bad}"
            )
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        for k, v in plm_paths.items():
            if v:
                print(f"[PLM] offline mode: {k} -> {v}")
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        for k, v in plm_paths.items():
            if not v:
                continue
            if os.path.isdir(v):
                print(f"[PLM][WARN] --plm_source=online but {k}={v!r} is a local directory; "
                      "HuggingFace will still load it locally.")
            else:
                print(f"[PLM] online mode: {k}=`{v}` will be fetched from HuggingFace Hub if needed")


def main():
    args = parse_args()
    _configure_plm_source(
        args.plm_source,
        {
            "plm_model_name": getattr(args, "plm_model_name", None),
            "teacher_plm_model_name": getattr(args, "teacher_plm_model_name", None),
            "teacher_compass_ptm_model_checkpoint": getattr(args, "teacher_compass_ptm_model_checkpoint", None),
        },
    )
    if args.opd_relabel_enable and args.opd_relabel_strategy == "none":
        raise ValueError("--opd_relabel_enable is set but --opd_relabel_strategy=none. Please choose a concrete strategy.")
    # set random seeds for reproducibility
    torch.manual_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    teacher_cache = None
    if args.teacher_mode in ("offline", "hybrid") and args.teacher_cache:
        teacher_cache = torch.load(args.teacher_cache, map_location="cpu")

    has_structure_columns = _has_teacher_structure_columns(args.train_csv)
    allow_online_teacher = args.teacher_mode in ("online", "hybrid") and has_structure_columns
    if args.teacher_mode == "online" and not has_structure_columns:
        raise ValueError(
            "teacher_mode='online' requires `sub_structure_path` and `kin_structure_path` columns in train_csv. "
            "Please switch to offline/hybrid with teacher_cache, or provide teacher-format CSV."
        )
    if allow_online_teacher:
        train_ds = DualViewPhosDataset(
            args.train_csv,
            args.protein_dir,
            max_seq_len=args.max_seq_len,
            kinase_max_seq_len=args.kinase_max_seq_len,
            kinase_truncation_strategy=args.kinase_truncation_strategy,
            kinase_functional_window=args.kinase_functional_window,
            plm_model_name=args.plm_model_name,
        )
        train_collate = collate_dual_view
    else:
        if args.teacher_mode == "hybrid" and not has_structure_columns:
            print(
                "[WARN] train_csv has no structure columns; hybrid mode will fallback to offline-only "
                "distillation on available teacher_cache."
            )
        train_ds = StudentPhosDataset(
            args.train_csv,
            args.protein_dir,
            max_seq_len=args.max_seq_len,
            kinase_max_seq_len=args.kinase_max_seq_len,
            kinase_truncation_strategy=args.kinase_truncation_strategy,
            kinase_functional_window=args.kinase_functional_window,
            plm_model_name=args.plm_model_name,
        )
        train_collate = collate_student
    valid_ds = StudentPhosDataset(
        args.valid_csv,
        args.protein_dir,
        max_seq_len=args.max_seq_len,
        kinase_max_seq_len=args.kinase_max_seq_len,
        kinase_truncation_strategy=args.kinase_truncation_strategy,
        kinase_functional_window=args.kinase_functional_window,
        plm_model_name=args.plm_model_name,
    )
    test_ds = StudentPhosDataset(
        args.test_csv,
        args.protein_dir,
        max_seq_len=args.max_seq_len,
        kinase_max_seq_len=args.kinase_max_seq_len,
        kinase_truncation_strategy=args.kinase_truncation_strategy,
        kinase_functional_window=args.kinase_functional_window,
        plm_model_name=args.plm_model_name,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=train_collate)
    train_loader_for_mining = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, collate_fn=train_collate)
    relabel_ds = None
    relabel_collate = None
    opd_teacher_view_ds = None
    opd_teacher_view_collate = None
    if getattr(args, "use_opd_like", False):
        if not has_structure_columns:
            raise ValueError(
                "--use_opd_like requires `sub_structure_path` and `kin_structure_path` "
                "columns in train_csv so the adaptive teacher can be updated and the "
                "hard-case cache regenerated. Aborting."
            )
        opd_teacher_view_ds = DualViewPhosDataset(
            args.train_csv,
            args.protein_dir,
            max_seq_len=args.max_seq_len,
            kinase_max_seq_len=args.kinase_max_seq_len,
            kinase_truncation_strategy=args.kinase_truncation_strategy,
            kinase_functional_window=args.kinase_functional_window,
            plm_model_name=args.plm_model_name,
        )
        opd_teacher_view_collate = collate_dual_view
    if (
        args.teacher_mode == "offline"
        and args.opd_hard_mining
        and args.opd_relabel_enable
        and args.opd_relabel_strategy == "mc_dropout"
    ):
        if has_structure_columns:
            relabel_ds = DualViewPhosDataset(
                args.train_csv,
                args.protein_dir,
                max_seq_len=args.max_seq_len,
                kinase_max_seq_len=args.kinase_max_seq_len,
                kinase_truncation_strategy=args.kinase_truncation_strategy,
                kinase_functional_window=args.kinase_functional_window,
                plm_model_name=args.plm_model_name,
            )
            relabel_collate = collate_dual_view
        else:
            print(
                "[OPD-Relabel][WARN] offline relabel requires teacher-format columns "
                "(`sub_structure_path`, `kin_structure_path`) in train_csv; relabel will be skipped."
            )
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_student)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_student)

    model = StudentModel(
        seq_dim=320 if args.sequence_encoder_type == "plm" else 320,
        sequence_encoder_type=args.sequence_encoder_type,
        plm_model_name=args.plm_model_name,
        plm_tuning_method=args.plm_tuning_method,
        plm_adapter_rank=args.plm_adapter_rank,
        freeze_plm_backbone=args.freeze_plm_backbone,
        plm_gradient_checkpointing=args.plm_gradient_checkpointing,
    ).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    if args.eval_only:
        eval_checkpoint = args.eval_checkpoint or os.path.join(args.save_dir, "student_best.pt")
        if not os.path.isfile(eval_checkpoint):
            raise FileNotFoundError(f"Student checkpoint not found: {eval_checkpoint}")
        print(f"[EvalOnly] loading student checkpoint: {eval_checkpoint}")
        model.load_state_dict(torch.load(eval_checkpoint, map_location=args.device))
        # Final evaluation is deliberately FP32. It is only a few batches and
        # avoids native bf16-kernel failures on a short final batch.
        test_m = run_epoch(
            model,
            test_loader,
            optimizer=None,
            device=args.device,
            phase="test",
            use_tqdm=args.use_tqdm,
            use_amp=False,
            amp_dtype="none",
        )
        print(f"[Student][Test] {test_m}")
        progress_path = args.progress_path or os.path.join(
            os.path.dirname(os.path.abspath(args.save_dir)), "progress.json"
        )
        if os.path.isfile(progress_path):
            with open(progress_path, "r", encoding="utf-8") as fin:
                progress = json.load(fin)
        else:
            progress = init_progress(
                progress_path,
                run_name=args.wandb_run_name,
                config_path=args.config_path,
                save_dir=args.save_dir,
                total_epochs=args.epochs,
                extra={"mode": "eval_only", "teacher_mode": args.teacher_mode},
            )
        finalize_progress(progress_path, progress, status="finished", test_metrics=test_m)
        metrics_path = os.path.join(args.save_dir, "test_metrics.json")
        tmp_metrics_path = f"{metrics_path}.tmp"
        with open(tmp_metrics_path, "w", encoding="utf-8") as fout:
            json.dump(test_m, fout, ensure_ascii=False, indent=2)
        os.replace(tmp_metrics_path, metrics_path)
        print(f"[EvalOnly] wrote test metrics: {metrics_path}")
        return
    pos_weight = None
    if args.pos_weight is not None:
        if isinstance(args.pos_weight, str) and "," in args.pos_weight:
            pos_weight = [float(x.strip()) for x in args.pos_weight.split(",") if x.strip()]
        elif args.pos_weight is not None:
            pos_weight = float(args.pos_weight)
    distill = DistillationLoss(
        alpha=args.alpha,
        beta=args.beta,
        temperature=args.temperature,
        loss_opt=args.loss_opt,
        feature_loss=args.feature_loss,
        allow_dim_truncation=args.allow_dim_truncation,
        normalize_feature_for_mse=args.normalize_feature_for_mse,
        pos_weight=pos_weight,
        use_uncertainty_weighting=args.use_uncertainty_weighting,
        uncertainty_temperature=args.uncertainty_temperature,
        uncertainty_min_weight=args.uncertainty_min_weight,
        uncertainty_warmup_epochs=args.uncertainty_warmup_epochs,
        enable_label_aware_kd=args.enable_label_aware_kd,
        reverse_suppression_weight=args.reverse_suppression_weight,
        reverse_suppression_gamma=args.reverse_suppression_gamma,
        reverse_suppression_warmup_epochs=args.reverse_suppression_warmup_epochs,
    )
    teacher_model = None
    need_teacher_model_for_relabel = (
        args.teacher_mode == "offline"
        and args.opd_hard_mining
        and args.opd_relabel_enable
        and args.opd_relabel_strategy == "mc_dropout"
    )
    need_teacher_model_for_opd_like = bool(getattr(args, "use_opd_like", False))
    if allow_online_teacher or need_teacher_model_for_relabel or need_teacher_model_for_opd_like:
        if not args.teacher_checkpoint:
            raise ValueError(
                "Building an in-memory teacher model requires --teacher_checkpoint "
                "(needed by MC-dropout relabel, online/hybrid mode, or --use_opd_like)."
            )
        state = _unwrap_state_dict(torch.load(args.teacher_checkpoint, map_location="cpu"))
        inferred_arch = _infer_teacher_arch(state, fallback_structure_encoder_type=args.teacher_structure_encoder_type)
        teacher_model = TeacherModel(
            seq_dim=inferred_arch["seq_dim"],
            struct_dim=inferred_arch["struct_dim"],
            rgcn_layers=inferred_arch["rgcn_layers"],
            structure_encoder_type=inferred_arch["structure_encoder_type"],
            sequence_encoder_type=inferred_arch["sequence_encoder_type"],
            substrate_sequence_encoder_type=args.teacher_substrate_sequence_encoder_type,
            plm_model_name=args.teacher_plm_model_name,
            plm_tuning_method=args.teacher_plm_tuning_method,
            plm_adapter_rank=args.plm_adapter_rank,
            freeze_plm_backbone=args.freeze_plm_backbone,
            plm_gradient_checkpointing=args.plm_gradient_checkpointing,
            use_residue_hard_alignment=args.use_residue_hard_alignment,
            compass_ptm_module_path=args.teacher_compass_ptm_module_path,
            compass_ptm_checkpoint=args.teacher_compass_ptm_checkpoint,
            compass_ptm_model_checkpoint=args.teacher_compass_ptm_model_checkpoint,
            compass_ptm_mode=args.teacher_compass_ptm_mode,
        ).to(args.device)
        _validate_teacher_checkpoint_keys(state, strict=args.teacher_checkpoint_strict)
        _safe_load_teacher_checkpoint(teacher_model, state, strict=args.teacher_checkpoint_strict)
        teacher_model.eval()

    # -----------------------------------------------------------------
    # OPD closed-loop state. Only allocated when --use_opd_like=true.
    # T0 = the loaded frozen anchor teacher; Tr = deep copy with only a
    # small trainable subset (LoRA/adapter/fusion/head by default). When
    # the flag is off none of the objects below are created and the
    # training path is byte-for-byte identical to the legacy flow.
    # -----------------------------------------------------------------
    opd_cfg = opd_config_from_args(args) if getattr(args, "use_opd_like", False) else None
    opd_anchor_teacher = None
    opd_adaptive_teacher = None
    opd_teacher_optimizer = None
    opd_trainable_summary = None
    opd_round_id = 0
    opd_hard_ids_history: list = []
    opd_last_hard_ids: list = []
    opd_state_path = None
    if opd_cfg is not None:
        if teacher_model is None:
            raise RuntimeError(
                "--use_opd_like requires an in-memory teacher model but "
                "teacher_model was not built. Check --teacher_checkpoint."
            )
        opd_anchor_teacher, opd_adaptive_teacher, opd_trainable_summary = build_adaptive_teacher(
            teacher_model, opd_cfg, verbose=True,
        )
        opd_adaptive_teacher.to(args.device)
        opd_teacher_optimizer = build_teacher_optimizer(opd_adaptive_teacher, opd_cfg.teacher_lr)
        if opd_teacher_optimizer is None:
            print("[OPD][WARN] No trainable parameters selected for Tr — teacher adaptation will be a no-op.")
        opd_state_path = os.path.join(args.save_dir, "opd_state.pt")
        # Optional resume from a previously saved OPD state.
        if getattr(args, "opd_resume_state", None):
            try:
                loaded = load_opd_checkpoint(
                    args.opd_resume_state,
                    opd_adaptive_teacher,
                    opd_teacher_optimizer,
                    map_location=args.device,
                )
                opd_round_id = int(loaded.get("round_id", 0))
                opd_hard_ids_history = [list(h) for h in loaded.get("hard_ids_history", [])]
                opd_last_hard_ids = list(loaded.get("last_hard_ids", []))
                print(
                    f"[OPD][Resume] round_id={opd_round_id} "
                    f"hard_ids_history_rounds={len(opd_hard_ids_history)} "
                    f"last_hard={len(opd_last_hard_ids)}"
                )
            except Exception as e:  # noqa: BLE001
                print(f"[OPD][Resume][WARN] failed to resume from {args.opd_resume_state}: {e}")

    trainable_params, total_params = count_parameters(model)
    print(
        f"[Student] trainable params: {trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / max(1, total_params):.2f}%)"
    )
    wandb_run = None
    if args.use_wandb:
        if importlib.util.find_spec("wandb") is None:
            raise ImportError("wandb is not installed. Please `pip install wandb` to use --use_wandb.")
        wandb = importlib.import_module("wandb")
        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            config=vars(args),
        )

    log_dir = os.path.join(args.save_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    config_stem = os.path.splitext(os.path.basename(args.config_path))[0]
    metrics_log_path = os.path.join(
        log_dir,
        f"metrics_{time.strftime('%Y%m%d_%H%M%S')}_{config_stem}.jsonl",
    )
    print(f"[MetricsLog] writing to {metrics_log_path}")
    def _log_metrics(record: dict):
        with open(metrics_log_path, "a", encoding="utf-8") as fout:
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    best_auroc = -1.0
    best_path = os.path.join(args.save_dir, "student_best.pt")
    no_improve_epochs = 0
    best_epoch: Optional[int] = None

    # Per-run progress JSON (consumed by external dashboards / tail -f).
    # Default location: runs/<run_name>/progress.json (i.e. the parent of ckpt/).
    if args.progress_path:
        progress_path = args.progress_path
    else:
        progress_path = os.path.join(os.path.dirname(os.path.abspath(args.save_dir)), "progress.json")
    progress = init_progress(
        progress_path,
        run_name=args.wandb_run_name,
        config_path=args.config_path,
        save_dir=args.save_dir,
        total_epochs=args.epochs,
        extra={"mode": "distill", "teacher_mode": args.teacher_mode},
    )
    print(f"[Progress] writing to {progress_path}")
    last_periodic_ckpt: Optional[str] = None

    def _mark_failed_on_exit():
        # If the process exits with status still "running", record it as failed
        # so external tooling can distinguish a crashed job from a clean finish.
        if progress.get("status") == "running":
            try:
                finalize_progress(progress_path, progress, status="failed",
                                  error="process exited before finalize")
            except Exception:
                pass
    atexit.register(_mark_failed_on_exit)

    for epoch in range(1, args.epochs + 1):
        train_m = run_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            device=args.device,
            distill=distill,
            teacher_cache=teacher_cache,
            teacher_model=teacher_model,
            teacher_mode=args.teacher_mode,
            epoch=epoch,
            phase="train",
            use_tqdm=args.use_tqdm,
            use_amp=args.mixed_precision != "none",
            amp_dtype=args.mixed_precision,
            grad_accum_steps=args.grad_accum_steps,
        )
        valid_m = run_epoch(
            model,
            valid_loader,
            optimizer=None,
            device=args.device,
            epoch=epoch,
            phase="valid",
            use_tqdm=args.use_tqdm,
            use_amp=args.mixed_precision != "none",
            amp_dtype=args.mixed_precision,
        )
        print(f"[Student][Epoch {epoch}] train={train_m} valid={valid_m}")
        if args.teacher_mode in ("online", "hybrid"):
            print(
                f"[KD][Epoch {epoch}] cache_hit_rate={train_m.get('cache_hit_rate', 0.0):.4f} "
                f"hits={int(train_m.get('cache_hits', 0))} misses={int(train_m.get('cache_misses', 0))} "
                f"online_fills={int(train_m.get('online_fills', 0))} "
                f"dual_view_alignment_fail={int(train_m.get('dual_view_alignment_fail', 0))}"
            )
        if wandb_run is not None:
            wandb_run.log({f"train/{k}": v for k, v in train_m.items()}, step=epoch)
            wandb_run.log({f"valid/{k}": v for k, v in valid_m.items()}, step=epoch)
        _log_metrics({
            "phase": "epoch",
            "epoch": epoch,
            "train": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in train_m.items()},
            "valid": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in valid_m.items()},
        })
        if valid_m["auroc"] > (best_auroc + args.early_stop_min_delta):
            best_auroc = valid_m["auroc"]
            torch.save(model.state_dict(), best_path)
            no_improve_epochs = 0
            best_epoch = epoch
        else:
            no_improve_epochs += 1

        # Periodic checkpoint (last `keep_last` retained). When --save_every_epoch
        # is on, save every epoch and retain all of them.
        if args.save_every_epoch:
            last_periodic_ckpt = save_periodic_ckpt(
                model.state_dict(),
                args.save_dir,
                epoch,
                keep_last=0,
            )
        elif args.checkpoint_every > 0 and epoch % args.checkpoint_every == 0:
            last_periodic_ckpt = save_periodic_ckpt(
                model.state_dict(),
                args.save_dir,
                epoch,
                args.checkpoint_keep_last,
            )

        # Atomic per-epoch progress write.
        update_progress(
            progress_path,
            progress,
            epoch=epoch,
            train_metrics=train_m,
            valid_metrics=valid_m,
            best_valid_auroc=best_auroc if best_epoch is not None else None,
            best_epoch=best_epoch,
            early_stop_counter=no_improve_epochs,
            last_ckpt=last_periodic_ckpt,
        )

        if args.early_stop_patience > 0 and no_improve_epochs >= args.early_stop_patience:
            print(
                f"[EarlyStop] Triggered at epoch {epoch}: "
                f"no AUROC improvement > {args.early_stop_min_delta} for {no_improve_epochs} epoch(s). "
                f"Best AUROC={best_auroc:.6f}"
            )
            break

        if (
            args.opd_hard_mining
            and epoch >= max(1, args.opd_start_epoch)
            and epoch % max(1, args.opd_mine_every_n_epoch) == 0
        ):
            if args.teacher_mode != "offline":
                if args.opd_relabel_enable:
                    print(f"[OPD-Relabel][WARN] teacher_mode={args.teacher_mode} does not support relabel in current flow; skipping relabel.")
                continue
            score_map = _score_train_samples_for_hard_mining(
                model,
                train_loader_for_mining,
                teacher_cache=teacher_cache,
                device=args.device,
                lam_u=args.opd_score_lambda_uncertainty,
                lam_l=args.opd_score_lambda_hard_loss,
                lam_d=args.opd_score_lambda_divergence,
            )
            hard_ids = _select_topk_sample_ids(score_map, args.opd_topk_ratio, args.opd_topk_min_count)
            print(f"[OPD-HardMining][Epoch {epoch}] mined={len(hard_ids)} / {len(score_map)}")
            relabel_count = 0
            relabel_time_sec = 0.0
            relabel_cache_path = None
            if args.opd_relabel_enable:
                if args.opd_relabel_strategy != "mc_dropout":
                    raise ValueError(f"Unsupported opd_relabel_strategy={args.opd_relabel_strategy}")
                if teacher_model is None:
                    print("[OPD-Relabel][WARN] teacher_model is unavailable; skipping relabel.")
                else:
                    if relabel_ds is None or relabel_collate is None:
                        print("[OPD-Relabel][WARN] relabel dataset is unavailable; skipping relabel.")
                    else:
                        relabel_ids = list(hard_ids)
                        if args.opd_relabel_max_samples > 0:
                            relabel_ids = relabel_ids[: int(args.opd_relabel_max_samples)]
                        relabel_count = len(relabel_ids)
                        if relabel_count > 0:
                            t0 = time.time()
                            relabel_batch_size = args.opd_relabel_batch_size if args.opd_relabel_batch_size > 0 else args.batch_size
                            patch_cache = _build_mc_dropout_relabel_patch_cache(
                                teacher_model=teacher_model,
                                dataset=relabel_ds,
                                collate_fn=relabel_collate,
                                hard_ids=relabel_ids,
                                device=args.device,
                                mc_passes=args.opd_mc_dropout_passes,
                                keep_feature_from=args.opd_mc_dropout_keep_feature_from,
                                relabel_batch_size=relabel_batch_size,
                                relabel_num_workers=args.opd_relabel_num_workers,
                            )
                            if teacher_cache is None:
                                teacher_cache = {}
                            for sid in relabel_ids:
                                if sid in patch_cache:
                                    teacher_cache[sid] = patch_cache[sid]
                            relabel_time_sec = time.time() - t0
                            print(f"[OPD-Relabel][Epoch {epoch}] relabeled={len(patch_cache)} passes={args.opd_mc_dropout_passes} time={relabel_time_sec:.2f}s")
                            if args.opd_relabel_write_every_epoch:
                                relabel_cache_path = args.opd_relabel_output_cache or os.path.join(
                                    args.save_dir, f"teacher_cache_relabel_epoch_{epoch}.pt"
                                )
                                _atomic_save_cache(teacher_cache, relabel_cache_path)
                                print(f"[OPD-Relabel][Epoch {epoch}] wrote relabeled cache to {relabel_cache_path}")
            if wandb_run is not None:
                mined_count = len(hard_ids)
                total_count = max(1, len(score_map))
                wandb_log = {
                    "opd/mined_count": mined_count,
                    "opd/mined_ratio": mined_count / total_count,
                    "opd/hard_weight": float(args.opd_hard_weight),
                    "opd/topk_ratio_cfg": float(args.opd_topk_ratio),
                    "opd/lambda_uncertainty": float(args.opd_score_lambda_uncertainty),
                    "opd/lambda_hard_loss": float(args.opd_score_lambda_hard_loss),
                    "opd/lambda_divergence": float(args.opd_score_lambda_divergence),
                    "opd/relabel_enabled": int(args.opd_relabel_enable),
                    "opd/relabel_strategy": 1 if args.opd_relabel_strategy == "mc_dropout" else 0,
                    "opd/relabel_count": int(relabel_count),
                    "opd/relabel_mc_passes": int(args.opd_mc_dropout_passes),
                    "opd/relabel_time_sec": float(relabel_time_sec),
                    "opd/cache_size_after_relabel": int(len(teacher_cache) if teacher_cache is not None else 0),
                }
                wandb_run.log(wandb_log, step=epoch)
                if relabel_cache_path:
                    print(f"[OPD-Relabel][WandB] opd/relabel_cache_path={relabel_cache_path}")
            _log_metrics({
                "phase": "opd",
                "epoch": epoch,
                "mined_count": len(hard_ids),
                "total_count": len(score_map),
                "mined_ratio": len(hard_ids) / max(1, len(score_map)),
                "hard_weight": float(args.opd_hard_weight),
                "relabel_enabled": bool(args.opd_relabel_enable),
                "relabel_strategy": args.opd_relabel_strategy,
                "relabel_count": int(relabel_count),
                "relabel_time_sec": float(relabel_time_sec),
                "relabel_cache_path": relabel_cache_path,
                "cache_size_after_relabel": int(len(teacher_cache) if teacher_cache is not None else 0),
            })
            sampler = _build_weighted_sampler_from_hard_ids(train_ds, hard_ids, args.opd_hard_weight)
            train_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=False,
                sampler=sampler,
                collate_fn=train_collate,
            )

        # -------------------------------------------------------------
        # OPD-inspired closed-loop refinement round. Runs strictly after
        # the (optional) legacy hard-mining block above so that:
        #   - the legacy path remains reachable when --use_opd_like is off
        #   - when on, the mined hard ids from THIS block drive teacher
        #     adaptation + cache refresh + hard-weighted resampling.
        # -------------------------------------------------------------
        if (
            opd_cfg is not None
            and args.teacher_mode == "offline"
            and epoch >= max(1, opd_cfg.warmup_epochs)
            and ((epoch - opd_cfg.warmup_epochs) % max(1, opd_cfg.interval) == 0)
        ):
            opd_round_id += 1
            teacher_version = f"round{opd_round_id}_epoch{epoch}"

            # 1) Hard-example mining on TRAIN split only.
            score_map = _score_train_samples_for_hard_mining(
                model,
                train_loader_for_mining,
                teacher_cache=teacher_cache,
                device=args.device,
                lam_u=args.opd_score_lambda_uncertainty,
                lam_l=args.opd_score_lambda_hard_loss,
                lam_d=args.opd_score_lambda_divergence,
            )
            opd_hard_ids = _select_topk_sample_ids(
                score_map,
                topk_ratio=opd_cfg.hard_ratio,
                topk_min_count=opd_cfg.min_hard_samples,
            )
            hard_ids_list = sorted(opd_hard_ids)

            # Hard-set overlap with the previous OPD round.
            if opd_last_hard_ids:
                prev = set(opd_last_hard_ids)
                overlap = len(prev & set(hard_ids_list))
                overlap_ratio = overlap / max(1, len(prev | set(hard_ids_list)))
            else:
                overlap = 0
                overlap_ratio = 0.0

            # 2) Disagreement BEFORE teacher update — telemetry on TRAIN split only.
            disagreement_before = compute_teacher_student_disagreement(
                model,
                teacher_cache or {},
                dataset=train_ds,
                collate_fn=train_collate,
                sample_ids=hard_ids_list,
                device=args.device,
                batch_size=args.batch_size,
            )

            # 3) Adapt Tr on the mined hard cases + replay batches from
            #    the full train pool (teacher view).
            adapt_metrics_dict = {}
            if (
                opd_adaptive_teacher is not None
                and opd_teacher_optimizer is not None
                and opd_teacher_view_ds is not None
                and hard_ids_list
            ):
                # Build a small teacher-view loader restricted to hard ids.
                sid_to_idx = {}
                for i in range(len(opd_teacher_view_ds)):
                    item = opd_teacher_view_ds[i]
                    sid_to_idx[item.get("sample_id", item.get("id"))] = i
                hard_indices = [sid_to_idx[s] for s in hard_ids_list if s in sid_to_idx]
                if hard_indices:
                    hard_subset = Subset(opd_teacher_view_ds, hard_indices)
                    hard_loader = DataLoader(
                        hard_subset,
                        batch_size=max(1, min(args.batch_size, opd_cfg.replay_batch_size * 2)),
                        shuffle=True,
                        collate_fn=opd_teacher_view_collate,
                    )
                    adapt_metrics = adapt_teacher(
                        adaptive_teacher=opd_adaptive_teacher,
                        anchor_teacher=opd_anchor_teacher,
                        teacher_optimizer=opd_teacher_optimizer,
                        hard_loader=hard_loader,
                        replay_dataset=opd_teacher_view_ds,
                        replay_collate_fn=opd_teacher_view_collate,
                        cfg=opd_cfg,
                        device=args.device,
                        round_id=opd_round_id,
                    )
                    adapt_metrics_dict = adapt_metrics.as_dict()

            # 4) Regenerate cache entries with the updated Tr.
            refresh_count = 0
            if opd_adaptive_teacher is not None and opd_teacher_view_ds is not None:
                teacher_cache, refresh_count = refresh_teacher_cache_for_hard_ids(
                    adaptive_teacher=opd_adaptive_teacher,
                    dataset=opd_teacher_view_ds,
                    collate_fn=opd_teacher_view_collate,
                    hard_ids=hard_ids_list,
                    teacher_cache=teacher_cache,
                    device=args.device,
                    round_id=opd_round_id,
                    teacher_version=teacher_version,
                    batch_size=max(1, min(args.batch_size, opd_cfg.replay_batch_size * 2)),
                )

            # 5) Disagreement AFTER teacher update — TRAIN split only.
            disagreement_after = compute_teacher_student_disagreement(
                model,
                teacher_cache or {},
                dataset=train_ds,
                collate_fn=train_collate,
                sample_ids=hard_ids_list,
                device=args.device,
                batch_size=args.batch_size,
            )

            # 6) Rebuild the training sampler with hard weighting so S_{r+1}
            #    sees the refreshed cache more often. This mirrors the legacy
            #    resampling path and does not change model architecture.
            sampler = _build_weighted_sampler_from_hard_ids(
                train_ds, set(hard_ids_list), opd_cfg.hard_weight,
            )
            train_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=False,
                sampler=sampler,
                collate_fn=train_collate,
            )

            # 7) Optional: mirror refreshed entries to on-disk cache.
            refreshed_cache_path = None
            if opd_cfg.refresh_all_target_cache and teacher_cache is not None:
                refreshed_cache_path = os.path.join(
                    args.save_dir, f"teacher_cache_opd_round_{opd_round_id:04d}.pt"
                )
                _atomic_save_cache(teacher_cache, refreshed_cache_path)
                print(f"[OPD][Round {opd_round_id}] wrote refreshed cache to {refreshed_cache_path}")

            # 8) Persist OPD state (adaptive teacher, optimizer, round id).
            opd_hard_ids_history.append(hard_ids_list)
            opd_last_hard_ids = hard_ids_list
            trainable_meta = (
                opd_trainable_summary.as_dict() if opd_trainable_summary is not None else {}
            )
            opd_state = build_opd_checkpoint(
                adaptive_teacher=opd_adaptive_teacher,
                teacher_optimizer=opd_teacher_optimizer,
                round_id=opd_round_id,
                teacher_version=teacher_version,
                hard_ids_history=opd_hard_ids_history,
                last_hard_ids=opd_last_hard_ids,
                cfg=opd_cfg,
                cache_meta={
                    "cache_size": int(len(teacher_cache) if teacher_cache is not None else 0),
                    "refresh_count": int(refresh_count),
                    "refreshed_cache_path": refreshed_cache_path,
                    "teacher_version": teacher_version,
                },
            )
            save_opd_checkpoint(opd_state, opd_state_path)

            # 9) Logging.
            log_row = {
                "phase": "opd_like",
                "epoch": epoch,
                "round_id": int(opd_round_id),
                "teacher_version": teacher_version,
                "hard_count": len(hard_ids_list),
                "hard_overlap_with_prev_round": int(overlap),
                "hard_overlap_ratio": float(overlap_ratio),
                "teacher_trainable_params": int(trainable_meta.get("trainable_params", 0)),
                "teacher_trainable_fraction": float(trainable_meta.get("trainable_fraction", 0.0)),
                "cache_refresh_count": int(refresh_count),
                "cache_size": int(len(teacher_cache) if teacher_cache is not None else 0),
                "disagreement_before": float(disagreement_before),
                "disagreement_after": float(disagreement_after),
                "disagreement_delta": float(disagreement_after - disagreement_before),
                **adapt_metrics_dict,
            }
            print(
                f"[OPD][Round {opd_round_id}][Epoch {epoch}] "
                f"hard={len(hard_ids_list)} overlap={overlap} "
                f"refresh={refresh_count} "
                f"disagreement {disagreement_before:.4f}->{disagreement_after:.4f} "
                f"teacher_hard_loss={adapt_metrics_dict.get('opd/teacher_hard_loss', 0.0):.4f} "
                f"replay={adapt_metrics_dict.get('opd/teacher_replay_loss', 0.0):.4f} "
                f"anchor_logit={adapt_metrics_dict.get('opd/teacher_anchor_logit_loss', 0.0):.4f}"
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "opd/round_id": int(opd_round_id),
                        "opd/hard_count": len(hard_ids_list),
                        "opd/hard_overlap": int(overlap),
                        "opd/hard_overlap_ratio": float(overlap_ratio),
                        "opd/cache_refresh_count": int(refresh_count),
                        "opd/disagreement_before": float(disagreement_before),
                        "opd/disagreement_after": float(disagreement_after),
                        "opd/disagreement_delta": float(disagreement_after - disagreement_before),
                        "opd/teacher_trainable_params": int(trainable_meta.get("trainable_params", 0)),
                        **adapt_metrics_dict,
                    },
                    step=epoch,
                )
            _log_metrics(log_row)

    model.load_state_dict(torch.load(best_path, map_location=args.device))
    test_m = run_epoch(
        model,
        test_loader,
        optimizer=None,
        device=args.device,
        phase="test",
        use_tqdm=args.use_tqdm,
        # Final testing is short; FP32 avoids native bf16 failures on a small
        # last batch and makes completion more robust than saving a few seconds.
        use_amp=False,
        amp_dtype="none",
    )
    print(f"[Student][Test] {test_m}")
    _log_metrics({
        "phase": "test",
        "test": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in test_m.items()},
        "best_valid_auroc": float(best_auroc),
    })
    if wandb_run is not None:
        wandb_run.log({f"test/{k}": v for k, v in test_m.items()}, step=args.epochs + 1)
        wandb_run.finish()

    progress["best_valid_auroc"] = float(best_auroc) if best_epoch is not None else None
    progress["best_epoch"] = best_epoch
    finalize_progress(progress_path, progress, status="finished", test_metrics=test_m)


if __name__ == "__main__":
    main()
