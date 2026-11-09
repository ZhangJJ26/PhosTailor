#!/usr/bin/env python3
"""Compare a kinase--phosphopeptide pair before and after mutation.

The wild-type phosphoacceptor must be the center residue of the peptide. The
script prints wild-type and mutant logits, sigmoid scores, and their changes.
Mutation coordinates are 1-based; for example, ``A5V`` replaces residue 5.

This module can also be imported:

    predictor = KinasePeptidePredictor()
    result = predictor.predict_mutation(
        kinase_sequence, peptide, peptide_mutations=["A5V"]
    )
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gearnet.dataset import ESMTokenizer  # noqa: E402
from gearnet.model import StudentModel  # noqa: E402


DEFAULT_CONFIG = REPO_ROOT / "config" / "inference.yaml"
DEFAULT_CHECKPOINT = REPO_ROOT / "checkpoints" / "student_best.pt"
VALID_AA = set("ACDEFGHIKLMNPQRSTVWYX")
MUTATION_RE = re.compile(r"^([A-Za-z])(\d+)([A-Za-z])$")


def _load_yaml(path: str | os.PathLike[str]) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _load_checkpoint_state(path: str | os.PathLike[str]) -> Dict[str, torch.Tensor]:
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        raw = torch.load(path, map_location="cpu")
    if isinstance(raw, dict) and "state_dict" in raw:
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise TypeError(f"Checkpoint is not a state_dict: {path}")
    return raw


def _infer_seq_dim(state_dict: Dict[str, torch.Tensor], fallback: int) -> int:
    weight = state_dict.get("classifier.weight")
    return int(weight.size(1)) if weight is not None else fallback


def _resolve_device(requested: Optional[str]) -> torch.device:
    if not requested or requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            warnings.warn(f"CUDA device {requested!r} is unavailable; using CPU.")
            return torch.device("cpu")
        if device.index is not None and device.index >= torch.cuda.device_count():
            warnings.warn(
                f"CUDA device {requested!r} does not exist "
                f"(device_count={torch.cuda.device_count()}); using cuda:0."
            )
            return torch.device("cuda:0")
    return device


def _configure_plm_source(source: str, model_name: str) -> None:
    if source == "offline":
        if not os.path.isdir(model_name):
            raise ValueError(
                "With plm_source='offline', plm_model_name must be an existing "
                f"local directory; got {model_name!r}."
            )
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)


def _compact_sequence(sequence: str) -> str:
    """Remove FASTA headers/whitespace and join sequence lines."""
    lines = [line.strip() for line in str(sequence).splitlines()]
    lines = [line for line in lines if line and not line.startswith(">")]
    return re.sub(r"\s+", "", "".join(lines))


def normalize_kinase_sequence(sequence: str) -> str:
    sequence = _compact_sequence(sequence).upper()
    if not sequence:
        raise ValueError("Kinase sequence is empty.")
    invalid = sorted(set(sequence) - VALID_AA)
    if invalid:
        raise ValueError(
            f"Kinase sequence contains unsupported character(s): {invalid}. "
            "Use the 20 standard amino-acid letters or X."
        )
    return sequence


def normalize_phosphopeptide(
    peptide: str,
    *,
    require_phosphoacceptor: bool = True,
    sequence_name: str = "Phosphopeptide",
) -> str:
    """Normalize a center-site peptide, including optional center pS/pT/pY."""
    peptide = _compact_sequence(peptide).replace("-", "_")
    peptide = re.sub(r"\[(?:p)?([STYsty])\]", r"\1", peptide)

    # A peptide written as seven residues + pS/pT/pY + seven residues has even
    # string length. Remove only this unambiguous center "p" marker.
    if len(peptide) % 2 == 0 and len(peptide) >= 2:
        right_center = len(peptide) // 2
        if peptide[right_center - 1] in {"p", "P"} and peptide[right_center].upper() in "STY":
            peptide = peptide[: right_center - 1] + peptide[right_center:]

    peptide = peptide.upper()
    if not peptide:
        raise ValueError(f"{sequence_name} is empty.")
    if len(peptide) % 2 == 0:
        raise ValueError(
            f"{sequence_name} length must be odd so the site is unique; got {len(peptide)}."
        )
    invalid = sorted(set(peptide) - (VALID_AA | {"_"}))
    if invalid:
        raise ValueError(
            f"Phosphopeptide contains unsupported character(s): {invalid}. "
            "Use amino-acid letters, X, or '_' for terminal padding."
        )
    center = peptide[len(peptide) // 2]
    if require_phosphoacceptor and center not in "STY":
        raise ValueError(
            f"The {sequence_name.lower()} center must be a phosphoacceptor S, T, or Y; "
            f"got {center!r} at 1-based position {len(peptide) // 2 + 1}."
        )
    if len(peptide) != 15:
        warnings.warn(
            f"The checkpoint was trained with 15-aa peptides; got {len(peptide)} aa. "
            "Inference is supported, but the score may be less reliable."
        )
    return peptide


def parse_mutations(
    values: Sequence[str], sequence_name: str
) -> List[Tuple[str, int, str]]:
    """Parse substitutions such as A5V; positions are 1-based."""
    mutations: List[Tuple[str, int, str]] = []
    seen_positions = set()
    for value in values:
        for notation in re.split(r"[,;\s]+", str(value).strip()):
            if not notation:
                continue
            match = MUTATION_RE.fullmatch(notation)
            if match is None:
                raise ValueError(
                    f"Invalid {sequence_name} mutation {notation!r}; expected a "
                    "substitution such as A5V (1-based position)."
                )
            reference, position_text, alternate = match.groups()
            reference, alternate = reference.upper(), alternate.upper()
            position = int(position_text)
            if reference not in VALID_AA or alternate not in VALID_AA:
                raise ValueError(
                    f"Invalid {sequence_name} mutation {notation!r}; residues must "
                    "be standard amino-acid letters or X."
                )
            if position < 1:
                raise ValueError(
                    f"Invalid {sequence_name} mutation {notation!r}; position must be >= 1."
                )
            if position in seen_positions:
                raise ValueError(
                    f"Multiple {sequence_name} mutations target position {position}."
                )
            seen_positions.add(position)
            mutations.append((reference, position, alternate))
    if not mutations:
        raise ValueError(f"No {sequence_name} mutations were provided.")
    return mutations


def apply_mutations(
    sequence: str,
    mutation_values: Sequence[str],
    sequence_name: str,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Apply validated substitutions and return the mutant plus an audit trail."""
    mutant = list(sequence)
    audit: List[Dict[str, Any]] = []
    for reference, position, alternate in parse_mutations(mutation_values, sequence_name):
        notation = f"{reference}{position}{alternate}"
        if position > len(sequence):
            raise ValueError(
                f"{sequence_name} mutation {notation} is outside the sequence "
                f"(length={len(sequence)})."
            )
        observed = sequence[position - 1]
        if observed != reference:
            raise ValueError(
                f"{sequence_name} mutation {notation} expects {reference!r}, but the "
                f"input contains {observed!r} at that position."
            )
        if reference == alternate:
            raise ValueError(
                f"{sequence_name} mutation {notation} does not change the sequence."
            )
        mutant[position - 1] = alternate
        audit.append(
            {
                "notation": notation,
                "position": position,
                "reference": reference,
                "alternate": alternate,
            }
        )
    return "".join(mutant), audit


def describe_sequence_changes(
    wild_type: str,
    mutant: str,
    sequence_name: str,
) -> List[Dict[str, Any]]:
    """Describe substitutions between two same-length explicit sequences."""
    if len(wild_type) != len(mutant):
        raise ValueError(
            f"Wild-type and mutant {sequence_name} lengths differ "
            f"({len(wild_type)} != {len(mutant)}); only substitutions are supported."
        )
    return [
        {
            "notation": f"{reference}{position}{alternate}",
            "position": position,
            "reference": reference,
            "alternate": alternate,
        }
        for position, (reference, alternate) in enumerate(zip(wild_type, mutant), start=1)
        if reference != alternate
    ]


def read_fasta(path: str | os.PathLike[str]) -> str:
    with open(path, "r", encoding="utf-8") as handle:
        return _compact_sequence(handle.read())


class KinasePeptidePredictor:
    """Reusable predictor that loads the model once and can score many calls."""

    def __init__(
        self,
        config_path: str | os.PathLike[str] = DEFAULT_CONFIG,
        checkpoint_path: str | os.PathLike[str] = DEFAULT_CHECKPOINT,
        *,
        device: Optional[str] = None,
        sequence_encoder_type: Optional[str] = None,
        plm_model_name: Optional[str] = None,
        plm_source: Optional[str] = None,
        plm_tuning_method: Optional[str] = None,
        plm_adapter_rank: Optional[int] = None,
        checkpoint_strict: bool = True,
        mixed_precision: str = "none",
    ):
        config = _load_yaml(config_path)
        self.checkpoint_path = str(checkpoint_path)
        self.device = _resolve_device(device or config.get("device"))
        self.max_seq_len = int(config.get("max_seq_len", 1022))
        self.kinase_max_seq_len = min(
            self.max_seq_len, int(config.get("kinase_max_seq_len", 1020))
        )
        self.sequence_encoder_type = sequence_encoder_type or str(
            config.get("sequence_encoder_type", "simple")
        )
        self.plm_model_name = plm_model_name or str(
            config.get("plm_model_name", "facebook/esm2_t6_8M_UR50D")
        )
        self.plm_source = plm_source or str(config.get("plm_source", "online"))
        self.plm_tuning_method = plm_tuning_method or str(
            config.get("plm_tuning_method", "adapter")
        )
        self.plm_adapter_rank = int(
            plm_adapter_rank
            if plm_adapter_rank is not None
            else config.get("plm_adapter_rank", 32)
        )
        self.freeze_plm_backbone = bool(config.get("freeze_plm_backbone", True))
        self.mixed_precision = mixed_precision

        if mixed_precision not in {"none", "fp16", "bf16"}:
            raise ValueError("mixed_precision must be one of: none, fp16, bf16")
        _configure_plm_source(self.plm_source, self.plm_model_name)

        state_dict = _load_checkpoint_state(self.checkpoint_path)
        fallback_dim = 480 if self.sequence_encoder_type == "plm" else 320
        seq_dim = _infer_seq_dim(state_dict, fallback_dim)
        self.tokenizer = ESMTokenizer(model_name=self.plm_model_name)
        self.model = StudentModel(
            seq_dim=seq_dim,
            sequence_encoder_type=self.sequence_encoder_type,
            plm_model_name=self.plm_model_name,
            plm_tuning_method=self.plm_tuning_method,
            plm_adapter_rank=self.plm_adapter_rank,
            freeze_plm_backbone=self.freeze_plm_backbone,
            plm_gradient_checkpointing=False,
        )
        incompatible = self.model.load_state_dict(state_dict, strict=False)
        if checkpoint_strict and (incompatible.missing_keys or incompatible.unexpected_keys):
            raise ValueError(
                "Checkpoint/model mismatch. "
                f"missing={list(incompatible.missing_keys)[:10]}, "
                f"unexpected={list(incompatible.unexpected_keys)[:10]}"
            )
        self.model.to(self.device).eval()

    def _score_normalized_pairs(
        self,
        pairs: Sequence[Tuple[str, str]],
    ) -> List[Dict[str, Any]]:
        """Score normalized pairs together so WT and mutant share one forward pass."""
        if not pairs:
            return []

        # Match StudentPhosDataset: use the peptide directly and head-truncate kinase.
        kinase_used = [kinase[: self.kinase_max_seq_len] for kinase, _ in pairs]
        batch = {
            "substrate_tokens": torch.stack(
                [self.tokenizer.encode(peptide, self.max_seq_len) for _, peptide in pairs]
            ).to(self.device),
            "kinase_tokens": torch.stack(
                [
                    self.tokenizer.encode(sequence, self.kinase_max_seq_len)
                    for sequence in kinase_used
                ]
            ).to(self.device),
            "position": torch.tensor(
                [len(peptide) // 2 + 1 for _, peptide in pairs],
                dtype=torch.long,
                device=self.device,
            ),
        }

        amp_enabled = self.mixed_precision != "none" and self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if self.mixed_precision == "bf16" else torch.float16
        with torch.inference_mode():
            with torch.autocast(
                device_type=self.device.type,
                dtype=amp_dtype,
                enabled=amp_enabled,
            ):
                logits = self.model(batch)["logits"].reshape(-1)
            probabilities = torch.sigmoid(logits)

        logits_cpu = logits.float().cpu().tolist()
        probabilities_cpu = probabilities.float().cpu().tolist()
        results = []
        for index, (kinase, peptide) in enumerate(pairs):
            results.append(
                {
                    "logit": float(logits_cpu[index]),
                    "probability": float(probabilities_cpu[index]),
                    "phosphopeptide": peptide,
                    "phosphosite_residue": peptide[len(peptide) // 2],
                    "phosphosite_position_in_peptide": len(peptide) // 2 + 1,
                    "peptide_length": len(peptide),
                    "kinase_length": len(kinase),
                    "kinase_length_used": len(kinase_used[index]),
                    "checkpoint": self.checkpoint_path,
                    "device": str(self.device),
                }
            )
        return results

    def predict(self, kinase_sequence: str, phosphopeptide: str) -> Dict[str, Any]:
        """Score one pair; retained for backward-compatible imports."""
        kinase = normalize_kinase_sequence(kinase_sequence)
        peptide = normalize_phosphopeptide(phosphopeptide)
        return self._score_normalized_pairs([(kinase, peptide)])[0]

    def predict_mutation(
        self,
        kinase_sequence: str,
        phosphopeptide: str,
        *,
        mutant_kinase_sequence: Optional[str] = None,
        mutant_phosphopeptide: Optional[str] = None,
        kinase_mutations: Optional[Sequence[str]] = None,
        peptide_mutations: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Compare WT and mutant scores for kinase and/or peptide substitutions."""
        if mutant_kinase_sequence is not None and kinase_mutations:
            raise ValueError(
                "Provide either mutant_kinase_sequence or kinase_mutations, not both."
            )
        if mutant_phosphopeptide is not None and peptide_mutations:
            raise ValueError(
                "Provide either mutant_phosphopeptide or peptide_mutations, not both."
            )
        if (
            mutant_kinase_sequence is None
            and mutant_phosphopeptide is None
            and not kinase_mutations
            and not peptide_mutations
        ):
            raise ValueError("Provide at least one kinase or phosphopeptide mutation.")

        wild_kinase = normalize_kinase_sequence(kinase_sequence)
        wild_peptide = normalize_phosphopeptide(phosphopeptide)
        mutant_kinase, mutant_peptide = wild_kinase, wild_peptide
        kinase_changes: List[Dict[str, Any]] = []
        peptide_changes: List[Dict[str, Any]] = []

        if mutant_kinase_sequence is not None:
            mutant_kinase = normalize_kinase_sequence(mutant_kinase_sequence)
            kinase_changes = describe_sequence_changes(
                wild_kinase, mutant_kinase, "kinase sequence"
            )
        elif kinase_mutations:
            mutant_kinase, kinase_changes = apply_mutations(
                wild_kinase, kinase_mutations, "kinase"
            )

        if mutant_phosphopeptide is not None:
            mutant_peptide = normalize_phosphopeptide(
                mutant_phosphopeptide,
                require_phosphoacceptor=False,
                sequence_name="Mutant phosphopeptide",
            )
            peptide_changes = describe_sequence_changes(
                wild_peptide, mutant_peptide, "phosphopeptide"
            )
        elif peptide_mutations:
            mutant_peptide, peptide_changes = apply_mutations(
                wild_peptide, peptide_mutations, "phosphopeptide"
            )
            mutant_peptide = normalize_phosphopeptide(
                mutant_peptide,
                require_phosphoacceptor=False,
                sequence_name="Mutant phosphopeptide",
            )

        if not kinase_changes and not peptide_changes:
            raise ValueError("The supplied mutant is identical to the wild type.")

        if mutant_peptide[len(mutant_peptide) // 2] not in "STY":
            warnings.warn(
                "The mutant peptide center is no longer S/T/Y. The returned value is "
                "an out-of-distribution counterfactual score, not a calibrated "
                "phosphorylation probability."
            )

        for change in kinase_changes:
            change["affects_model_input"] = change["position"] <= self.kinase_max_seq_len
        for change in peptide_changes:
            change["affects_model_input"] = True
        if kinase_changes and not peptide_changes and not any(
            change["affects_model_input"] for change in kinase_changes
        ):
            warnings.warn(
                "All kinase mutations are beyond kinase_max_seq_len and are truncated "
                "before inference; WT and mutant model inputs are identical."
            )

        wild_result, mutant_result = self._score_normalized_pairs(
            [(wild_kinase, wild_peptide), (mutant_kinase, mutant_peptide)]
        )
        wild_score = wild_result["probability"]
        mutant_score = mutant_result["probability"]
        delta_score = mutant_score - wild_score
        delta_logit = mutant_result["logit"] - wild_result["logit"]
        fold_change = mutant_score / wild_score if wild_score > 0.0 else None
        relative_change_percent = (
            delta_score / wild_score * 100.0 if wild_score > 0.0 else None
        )
        tolerance = 1e-12
        direction = (
            "increased"
            if delta_score > tolerance
            else "decreased"
            if delta_score < -tolerance
            else "unchanged"
        )

        return {
            "wild_type": wild_result,
            "mutant": mutant_result,
            "comparison": {
                "wild_type_score": wild_score,
                "mutant_score": mutant_score,
                "delta_score": delta_score,
                "delta_logit": delta_logit,
                "fold_change": fold_change,
                "relative_change_percent": relative_change_percent,
                "direction": direction,
            },
            "mutations": {
                "kinase": kinase_changes,
                "phosphopeptide": peptide_changes,
            },
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score a kinase--phosphopeptide pair, optionally compare a mutation.",
        epilog=(
            "Examples: --peptide-mutation A5V; "
            "--peptide-mutation A5V,G11D; "
            "--mutant-peptide AAAAAAASAAAAAAA; "
            "--kinase-mutation V600E"
        ),
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    kinase_group = parser.add_mutually_exclusive_group(required=True)
    kinase_group.add_argument("--kinase-seq", help="Wild-type kinase amino-acid sequence.")
    kinase_group.add_argument("--kinase-fasta", help="Single-record wild-type kinase FASTA.")
    parser.add_argument(
        "--peptide",
        required=True,
        help=(
            "Wild-type odd-length center-site peptide "
            "(recommended: 15 aa; center must be S/T/Y)."
        ),
    )

    mutant_peptide_group = parser.add_mutually_exclusive_group()
    mutant_peptide_group.add_argument(
        "--mutant-peptide",
        help="Complete mutant peptide; length must match --peptide.",
    )
    mutant_peptide_group.add_argument(
        "--peptide-mutation",
        action="append",
        help=(
            "Peptide substitution(s), e.g. A5V or A5V,G11D. Positions are "
            "1-based; repeat this option for more substitutions."
        ),
    )

    mutant_kinase_group = parser.add_mutually_exclusive_group()
    mutant_kinase_group.add_argument(
        "--mutant-kinase-seq",
        help="Complete mutant kinase sequence; length must match the wild type.",
    )
    mutant_kinase_group.add_argument(
        "--mutant-kinase-fasta",
        help="Single-record mutant kinase FASTA; length must match the wild type.",
    )
    mutant_kinase_group.add_argument(
        "--kinase-mutation",
        action="append",
        help=(
            "Kinase substitution(s), e.g. V600E. Positions are 1-based; "
            "repeat this option or use a comma-separated list."
        ),
    )

    parser.add_argument(
        "--device",
        default=None,
        help="PyTorch device. Default: config value; unavailable CUDA falls back safely.",
    )
    parser.add_argument("--sequence-encoder-type", choices=["simple", "plm"])
    parser.add_argument("--plm-model-name")
    parser.add_argument("--plm-source", choices=["online", "offline"])
    parser.add_argument("--plm-tuning-method", choices=["adapter", "lora", "full"])
    parser.add_argument("--plm-adapter-rank", type=int)
    parser.add_argument("--mixed-precision", choices=["none", "fp16", "bf16"], default="none")
    parser.add_argument("--checkpoint-non-strict", action="store_true")
    args = parser.parse_args()
    return args


def main() -> None:
    args = parse_args()
    kinase_sequence = (
        read_fasta(args.kinase_fasta) if args.kinase_fasta else args.kinase_seq
    )
    mutant_kinase_sequence = (
        read_fasta(args.mutant_kinase_fasta)
        if args.mutant_kinase_fasta
        else args.mutant_kinase_seq
    )
    predictor = KinasePeptidePredictor(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=args.device,
        sequence_encoder_type=args.sequence_encoder_type,
        plm_model_name=args.plm_model_name,
        plm_source=args.plm_source,
        plm_tuning_method=args.plm_tuning_method,
        plm_adapter_rank=args.plm_adapter_rank,
        checkpoint_strict=not args.checkpoint_non_strict,
        mixed_precision=args.mixed_precision,
    )
    if not any((mutant_kinase_sequence, args.mutant_peptide, args.kinase_mutation, args.peptide_mutation)):
        print(json.dumps(predictor.predict(kinase_sequence, args.peptide), indent=2, ensure_ascii=False))
        return
    result = predictor.predict_mutation(
        kinase_sequence,
        args.peptide,
        mutant_kinase_sequence=mutant_kinase_sequence,
        mutant_phosphopeptide=args.mutant_peptide,
        kinase_mutations=args.kinase_mutation,
        peptide_mutations=args.peptide_mutation,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
