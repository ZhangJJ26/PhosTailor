import math
from typing import Dict, Optional
from contextlib import nullcontext

import torch
from tqdm.auto import tqdm


def _rank_auc_and_average_precision(probs, labels):
    """Compute tie-aware AUROC / AP without sklearn's native metric kernels."""
    pairs = [(float(p), int(y)) for p, y in zip(probs, labels)]
    num_pos = sum(y for _, y in pairs)
    num_neg = len(pairs) - num_pos
    if num_pos == 0 or num_neg == 0:
        return 0.0, 0.0

    # AUROC as the probability that a positive is ranked above a negative.
    # Score ties contribute 0.5, matching the standard rank definition.
    concordant = 0.0
    negatives_below = 0
    ascending = sorted(pairs, key=lambda item: item[0])
    index = 0
    while index < len(ascending):
        end = index + 1
        while end < len(ascending) and ascending[end][0] == ascending[index][0]:
            end += 1
        group = ascending[index:end]
        group_pos = sum(y for _, y in group)
        group_neg = len(group) - group_pos
        concordant += group_pos * negatives_below + 0.5 * group_pos * group_neg
        negatives_below += group_neg
        index = end
    auroc = concordant / (num_pos * num_neg)

    # Non-interpolated average precision, grouped by equal scores so ties are
    # deterministic and consistent with sklearn's binary AP definition.
    average_precision = 0.0
    true_positives = 0
    false_positives = 0
    descending = sorted(pairs, key=lambda item: item[0], reverse=True)
    index = 0
    while index < len(descending):
        end = index + 1
        while end < len(descending) and descending[end][0] == descending[index][0]:
            end += 1
        group = descending[index:end]
        group_pos = sum(y for _, y in group)
        group_neg = len(group) - group_pos
        true_positives += group_pos
        false_positives += group_neg
        precision = true_positives / max(1, true_positives + false_positives)
        average_precision += precision * (group_pos / num_pos)
        index = end
    return float(auroc), float(average_precision)


def compute_binary_metrics(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    # Keep metric computation in controlled Python / PyTorch code. Apart from
    # supporting bf16, this avoids rare native SIGFPE crashes observed in
    # sklearn after a long CUDA training run.
    probs = torch.sigmoid(logits.float()).detach().cpu().reshape(-1).tolist()
    y = [int(value >= 0.5) for value in labels.float().detach().cpu().reshape(-1).tolist()]
    pred = [int(value >= 0.5) for value in probs]

    tp = sum(int(p == 1 and target == 1) for p, target in zip(pred, y))
    tn = sum(int(p == 0 and target == 0) for p, target in zip(pred, y))
    fp = sum(int(p == 1 and target == 0) for p, target in zip(pred, y))
    fn = sum(int(p == 0 and target == 1) for p, target in zip(pred, y))
    total = tp + tn + fp + fn
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1_denom = 2 * tp + fp + fn
    mcc_denom = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = ((tp * tn - fp * fn) / math.sqrt(mcc_denom)) if mcc_denom > 0 else 0.0
    auroc, auprc = _rank_auc_and_average_precision(probs, y)

    metrics = {
        "acc": float((tp + tn) / max(1, total)),
        "f1": float((2 * tp / f1_denom) if f1_denom > 0 else 0.0),
        "precision": float(precision),
        "recall": float(recall),
        "mcc": float(mcc),
        "fpr": float(fp / max(1, fp + tn)),
        "fnr": float(fn / max(1, fn + tp)),
        "auroc": auroc,
        "auprc": auprc,
    }
    return metrics


def run_epoch(
    model,
    loader,
    optimizer=None,
    device: str = "cuda",
    distill: Optional[object] = None,
    teacher_cache: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    teacher_model=None,
    teacher_mode: str = "offline",
    epoch: Optional[int] = None,
    phase: str = "train",
    use_tqdm: bool = True,
    use_amp: bool = False,
    amp_dtype: str = "bf16",
    grad_accum_steps: int = 1,
):
    def _move_to_device(obj):
        if torch.is_tensor(obj):
            return obj.to(device)
        if isinstance(obj, dict):
            return {k: _move_to_device(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_move_to_device(v) for v in obj]
        return obj

    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_loss_weight = 0
    all_logits = []
    all_labels = []
    component_sums = {
        "loss_total": 0.0,
        "loss_hard": 0.0,
        "loss_kd": 0.0,
        "loss_feature": 0.0,
        "loss_hard_weighted": 0.0,
        "loss_kd_weighted": 0.0,
        "loss_feature_weighted": 0.0,
        "loss_alpha": 0.0,
        "loss_beta": 0.0,
        "loss_temperature": 0.0,
    }

    progress_desc = f"{phase.capitalize()}"
    if epoch is not None:
        progress_desc += f" Epoch {epoch}"

    iterator = tqdm(loader, desc=progress_desc, leave=False) if use_tqdm else loader
    if is_train:
        optimizer.zero_grad(set_to_none=True)

    amp_enabled = use_amp and str(device).startswith("cuda") and torch.cuda.is_available()
    amp_dtype_obj = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == "fp16")
    if teacher_model is not None:
        teacher_model.eval()
    cache_hit_total = 0
    cache_miss_total = 0
    online_fill_total = 0
    alignment_checked = 0
    alignment_failed = 0

    grad_ctx = nullcontext() if is_train else torch.no_grad()
    with grad_ctx:
        for step_idx, batch in enumerate(iterator, start=1):
            kd_out = None
            batch = _move_to_device(batch)
            student_batch = batch.get("student_inputs", batch)
            teacher_batch = batch.get("teacher_inputs", batch)
            if "label" not in batch:
                raise ValueError("Batch missing `label` for loss computation")
            sample_ids = batch.get("sample_id", batch.get("id", []))
            if isinstance(sample_ids, list):
                alignment_checked += len(sample_ids)
            if "alignment_ok" in batch and not batch["alignment_ok"]:
                alignment_failed += int(batch["label"].size(0))
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=amp_dtype_obj, enabled=True)
                if amp_enabled
                else nullcontext()
            )
            with amp_ctx:
                out = model(student_batch)

                if distill is None:
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"], batch["label"])
                    loss_weight = batch["label"].size(0)
                else:
                    use_cache = teacher_mode in ("offline", "hybrid")
                    use_online = teacher_mode in ("online", "hybrid")
                    batch_size = batch["label"].size(0)
                    cache_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
                    teacher_feature_chunks = [None] * batch_size
                    teacher_logits_chunks = [None] * batch_size

                    if use_cache and teacher_cache is not None:
                        for idx, sample_id in enumerate(sample_ids):
                            if sample_id in teacher_cache:
                                teacher_feature_chunks[idx] = teacher_cache[sample_id]["feature"].to(device)
                                teacher_logits_chunks[idx] = teacher_cache[sample_id]["logits"].to(device)
                                cache_mask[idx] = True
                    cache_hit_total += int(cache_mask.sum().item())

                    missing_mask = ~cache_mask
                    cache_miss_total += int(missing_mask.sum().item())
                    if use_online and bool(missing_mask.any()):
                        if teacher_model is None:
                            raise ValueError("teacher_model is required for online/hybrid distillation mode")
                        with torch.no_grad():
                            teacher_out = teacher_model(teacher_batch)
                            online_feature = teacher_out["feature"].detach()
                            online_logits = teacher_out["logits"].detach()
                        missing_indices = torch.nonzero(missing_mask, as_tuple=False).squeeze(-1).tolist()
                        online_fill_total += len(missing_indices)
                        for idx in missing_indices:
                            teacher_feature_chunks[idx] = online_feature[idx]
                            teacher_logits_chunks[idx] = online_logits[idx]

                    available_mask = torch.tensor(
                        [feat is not None and logit is not None for feat, logit in zip(teacher_feature_chunks, teacher_logits_chunks)],
                        dtype=torch.bool,
                        device=device,
                    )
                    missing_count = int((~available_mask).sum().item())

                    if bool(available_mask.any()):
                        kd_indices = torch.nonzero(available_mask, as_tuple=False).squeeze(-1)
                        teacher_feature = torch.stack([teacher_feature_chunks[i] for i in kd_indices.tolist()], dim=0)
                        teacher_logits = torch.stack([teacher_logits_chunks[i] for i in kd_indices.tolist()], dim=0)

                        feature_sample_weight = None
                        if hasattr(distill, "use_uncertainty_weighting") and distill.use_uncertainty_weighting:
                            feature_sample_weight = distill.compute_uncertainty_weight(
                                teacher_logits,
                                current_epoch=epoch,
                            )

                        kd_out = distill(
                            out["feature"][kd_indices],
                            out["logits"][kd_indices],
                            batch["label"][kd_indices],
                            teacher_feature,
                            teacher_logits,
                            kd_sample_weight=None,
                            feature_sample_weight=feature_sample_weight,
                            current_epoch=epoch,
                            return_components=True,
                        )
                        kd_loss = kd_out["loss"] if isinstance(kd_out, dict) else kd_out
                        kd_count = int(available_mask.sum().item())
                    else:
                        kd_loss = None
                        kd_count = 0

                    if missing_count > 0:
                        if teacher_mode == "offline":
                            bce_loss = None
                        else:
                            bce_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                                out["logits"][~available_mask],
                                batch["label"][~available_mask],
                            )
                    else:
                        bce_loss = None

                    if kd_loss is not None and bce_loss is not None:
                        loss = (kd_loss * kd_count + bce_loss * missing_count) / max(1, kd_count + missing_count)
                        loss_weight = kd_count + missing_count
                    elif kd_loss is not None:
                        loss = kd_loss
                        loss_weight = kd_count
                    elif bce_loss is not None:
                        loss = bce_loss
                        loss_weight = missing_count
                    elif teacher_mode == "offline":
                        if use_tqdm:
                            iterator.set_postfix(loss="skip(no teacher)")
                        continue
                    else:
                        raise ValueError("Failed to compute loss for current batch")

            if is_train:
                loss_to_backward = loss / max(1, grad_accum_steps)
                if scaler.is_enabled():
                    scaler.scale(loss_to_backward).backward()
                else:
                    loss_to_backward.backward()

                should_step = (step_idx % max(1, grad_accum_steps) == 0) or (step_idx == len(loader))
                if should_step:
                    if scaler.is_enabled():
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.item()) * loss_weight
            if distill is not None and isinstance(kd_out, dict):
                component_sums["loss_total"] += float(kd_out["loss"].item()) * loss_weight
                component_sums["loss_hard"] += float(kd_out["hard_loss"].item()) * loss_weight
                component_sums["loss_kd"] += float(kd_out["kd_loss"].item()) * loss_weight
                component_sums["loss_feature"] += float(kd_out["feat_loss"].item()) * loss_weight
                component_sums["loss_hard_weighted"] += float(kd_out["weighted_hard_loss"].item()) * loss_weight
                component_sums["loss_kd_weighted"] += float(kd_out["weighted_kd_loss"].item()) * loss_weight
                component_sums["loss_feature_weighted"] += float(kd_out["weighted_feat_loss"].item()) * loss_weight
                component_sums["loss_alpha"] += float(kd_out["alpha"].item()) * loss_weight
                component_sums["loss_beta"] += float(kd_out["beta"].item()) * loss_weight
                component_sums["loss_temperature"] += float(kd_out["temperature"].item()) * loss_weight
            total_loss_weight += int(loss_weight)
            all_logits.append(out["logits"].detach().cpu())
            all_labels.append(batch["label"].detach().cpu())

            if use_tqdm:
                iterator.set_postfix(loss=f"{loss.item():.4f}")

    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    metrics = compute_binary_metrics(logits, labels)
    metrics["loss"] = total_loss / max(1, total_loss_weight)
    if distill is not None:
        if total_loss_weight > 0:
            metrics["loss_total"] = component_sums["loss_total"] / total_loss_weight
            metrics["loss_hard"] = component_sums["loss_hard"] / total_loss_weight
            metrics["loss_kd"] = component_sums["loss_kd"] / total_loss_weight
            metrics["loss_feature"] = component_sums["loss_feature"] / total_loss_weight
            metrics["loss_hard_weighted"] = component_sums["loss_hard_weighted"] / total_loss_weight
            metrics["loss_kd_weighted"] = component_sums["loss_kd_weighted"] / total_loss_weight
            metrics["loss_feature_weighted"] = component_sums["loss_feature_weighted"] / total_loss_weight
            metrics["loss_alpha"] = component_sums["loss_alpha"] / total_loss_weight
            metrics["loss_beta"] = component_sums["loss_beta"] / total_loss_weight
            metrics["loss_temperature"] = component_sums["loss_temperature"] / total_loss_weight
        metrics["cache_hits"] = float(cache_hit_total)
        metrics["cache_misses"] = float(cache_miss_total)
        denom = max(1, cache_hit_total + cache_miss_total)
        metrics["cache_hit_rate"] = float(cache_hit_total / denom)
        metrics["online_fills"] = float(online_fill_total)
    if alignment_checked > 0:
        metrics["dual_view_alignment_fail"] = float(alignment_failed)
        metrics["dual_view_alignment_fail_rate"] = float(alignment_failed / max(1, alignment_checked))
    return metrics
