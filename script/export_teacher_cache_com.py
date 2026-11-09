import argparse
import importlib
import importlib.util
import os
import sys
from types import SimpleNamespace

import torch
import yaml
from tqdm.auto import tqdm
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gearnet.dataset import TeacherPhosDataset, collate_teacher
from gearnet.model import TeacherModel


@torch.no_grad()
def build_teacher_cache(model, loader, device: str):
    model.eval()
    cache = {}
    for batch in tqdm(loader, total=len(loader), desc="Export teacher cache", unit="batch", dynamic_ncols=True):
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        out = model(batch)
        sample_ids = batch.get("sample_id", batch["id"])
        for i, sample_id in enumerate(sample_ids):
            cache[sample_id] = {
                "feature": out["feature"][i].detach().cpu(),
                "logits": out["logits"][i].detach().cpu(),
            }
    return cache


def parse_args():
    p = argparse.ArgumentParser(description="Export teacher_cache.pt for teacher with compass-ptm substrate encoder")
    p.add_argument("--config", default="config/cache.yaml")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_csv")
    p.add_argument("--valid_csv")
    p.add_argument("--test_csv")
    p.add_argument("--protein_dir")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cache_split", choices=["train", "valid", "test"], default="train")
    p.add_argument("--output", required=True)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_seq_len", type=int, default=1022)
    p.add_argument("--kinase_max_seq_len", type=int, default=1020)
    p.add_argument("--kinase_truncation_strategy", choices=["head", "functional"], default="functional")
    p.add_argument("--kinase_functional_window", type=int, default=96)
    # p.add_argument("--sequence_structure_mode", choices=["independent", "prefer_structure", "strict"], default="prefer_structure")
    p.add_argument("--num_workers", type=int, default=0)

    p.add_argument("--structure_encoder_type", choices=["gvp", "gcn", "gat", "rgcn"], default="gvp")
    p.add_argument("--structure_dim", type=int, default=512)
    p.add_argument("--structure_layers", type=int, default=2)
    p.add_argument("--structure_edge_dim", type=int, default=14)
    p.add_argument("--structure_num_relations", type=int, default=3)
    p.add_argument("--max_struct_nodes", type=int, default=1020)

    p.add_argument("--sequence_encoder_type", choices=["simple", "plm"], default="plm")
    p.add_argument("--plm_model_name", default="facebook/esm2_t33_650M_UR50D")
    p.add_argument("--plm_tuning_method", choices=["adapter", "lora", "full"], default="lora")
    p.add_argument("--plm_adapter_rank", type=int, default=32)
    p.add_argument("--freeze_plm_backbone", dest="freeze_plm_backbone", action="store_true")
    p.add_argument("--no_freeze_plm_backbone", dest="freeze_plm_backbone", action="store_false")
    p.set_defaults(freeze_plm_backbone=True)
    p.add_argument("--plm_gradient_checkpointing", dest="plm_gradient_checkpointing", action="store_true")
    p.add_argument("--no_plm_gradient_checkpointing", dest="plm_gradient_checkpointing", action="store_false")
    p.set_defaults(plm_gradient_checkpointing=True)

    p.add_argument("--substrate_sequence_encoder_type", choices=["simple", "plm", "compass-ptm"], default="compass-ptm")
    p.add_argument("--compass_ptm_module_path", default=None)
    p.add_argument("--compass_ptm_checkpoint", default=None)
    p.add_argument("--compass_ptm_model_checkpoint", default="facebook/esm2_t33_650M_UR50D")
    p.add_argument("--compass_ptm_mode", default="lora")

    p.add_argument("--use_residue_hard_alignment", dest="use_residue_hard_alignment", action="store_true")
    p.add_argument("--no_use_residue_hard_alignment", dest="use_residue_hard_alignment", action="store_false")
    p.set_defaults(use_residue_hard_alignment=False)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--graph_cache_dir", default=None)
    p.add_argument("--precompute_graphs", action="store_true")
    p.add_argument("--force_rebuild_graph_cache", action="store_true")
    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--wandb_project", default="sperm-site")
    p.add_argument("--wandb_entity", default=None)
    p.add_argument("--wandb_run_name", default=None)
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

    required = ["train_csv", "valid_csv", "test_csv", "protein_dir", "checkpoint", "output"]
    if merged.get("substrate_sequence_encoder_type") == "compass-ptm":
        required += ["compass_ptm_module_path", "compass_ptm_checkpoint"]
    missing = [k for k in required if not merged.get(k)]
    if missing:
        raise ValueError(f"Missing required config fields: {missing}")

    return SimpleNamespace(**merged)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    wandb_run = None
    if args.use_wandb:
        if importlib.util.find_spec("wandb") is None:
            raise ImportError("wandb is not installed. Please `pip install wandb` to use --use_wandb.")
        wandb = importlib.import_module("wandb")
        wandb_run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=args.wandb_run_name, config=vars(args))

    datasets = {
        split: TeacherPhosDataset(
            getattr(args, f"{split}_csv"),
            args.protein_dir,
            max_seq_len=args.max_seq_len,
            max_struct_nodes=args.max_struct_nodes,
            kinase_max_seq_len=args.kinase_max_seq_len,
            kinase_truncation_strategy=args.kinase_truncation_strategy,
            kinase_functional_window=args.kinase_functional_window,
            # sequence_structure_mode=args.sequence_structure_mode,
            graph_cache_dir=args.graph_cache_dir,
            precompute_graphs=args.precompute_graphs,
            force_rebuild_graph_cache=args.force_rebuild_graph_cache,
        )
        for split in ("train", "valid", "test")
    }

    loader = DataLoader(
        datasets[args.cache_split],
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_teacher,
        num_workers=args.num_workers,
    )

    model = TeacherModel(
        seq_dim=1280 if args.sequence_encoder_type == "plm" else 256,
        struct_dim=args.structure_dim,
        rgcn_layers=args.structure_layers,
        structure_encoder_type=args.structure_encoder_type,
        structure_edge_dim=args.structure_edge_dim,
        structure_num_relations=args.structure_num_relations,
        sequence_encoder_type=args.sequence_encoder_type,
        substrate_sequence_encoder_type=args.substrate_sequence_encoder_type,
        plm_model_name=args.plm_model_name,
        plm_tuning_method=args.plm_tuning_method,
        plm_adapter_rank=args.plm_adapter_rank,
        freeze_plm_backbone=args.freeze_plm_backbone,
        plm_gradient_checkpointing=args.plm_gradient_checkpointing,
        use_residue_hard_alignment=args.use_residue_hard_alignment,
        compass_ptm_module_path=args.compass_ptm_module_path,
        compass_ptm_checkpoint=args.compass_ptm_checkpoint,
        compass_ptm_model_checkpoint=args.compass_ptm_model_checkpoint,
        compass_ptm_mode=args.compass_ptm_mode,
    ).to(args.device)

    state = torch.load(args.checkpoint, map_location=args.device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)

    cache = build_teacher_cache(model, loader, args.device)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    torch.save(cache, args.output)
    print(f"Saved teacher cache to: {args.output}")
    print(f"Cached split: {args.cache_split}")
    print(f"Cached samples: {len(cache)}")
    if wandb_run is not None:
        wandb_run.log({"cache/samples": len(cache), "cache/split": args.cache_split})
        wandb_run.finish()


if __name__ == "__main__":
    main()
