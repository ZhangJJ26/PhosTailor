import argparse
import importlib
import importlib.util
import os
import sys

import torch
import yaml
from types import SimpleNamespace
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gearnet.dataset import TeacherPhosDataset, collate_teacher
from gearnet.model import TeacherModel
from gearnet.task import run_epoch


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def parse_args():
    p = argparse.ArgumentParser(description="Teacher training (plain PyTorch)")
    p.add_argument("--config", default="config/teacher.yaml")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_csv")
    p.add_argument("--valid_csv")
    p.add_argument("--test_csv")
    p.add_argument("--protein_dir")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_seq_len", type=int, default=1022)
    p.add_argument("--kinase_max_seq_len", type=int, default=1020)
    p.add_argument("--kinase_truncation_strategy", choices=["head", "functional"], default="head")
    p.add_argument("--kinase_functional_window", type=int, default=96)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--structure_encoder_type", choices=["gvp", "gcn", "gat", "rgcn"], default="gvp")
    p.add_argument("--structure_dim", type=int, default=256)
    p.add_argument("--structure_layers", type=int, default=2)
    p.add_argument("--structure_edge_dim", type=int, default=14)
    p.add_argument("--structure_num_relations", type=int, default=3)
    p.add_argument("--max_struct_nodes", type=int, default=512)
    p.add_argument("--sequence_encoder_type", choices=["simple", "plm"], default="simple")
    p.add_argument("--substrate_sequence_encoder_type", choices=["simple", "plm", "compass-ptm"], default=None)
    p.add_argument("--plm_model_name", default="facebook/esm2_t33_650M_UR50D")
    p.add_argument("--compass_ptm_module_path", default=None)
    p.add_argument("--compass_ptm_checkpoint", default=None)
    p.add_argument("--compass_ptm_model_checkpoint", default="facebook/esm2_t33_650M_UR50D")
    p.add_argument("--compass_ptm_mode", default="lora")
    p.add_argument("--plm_tuning_method", choices=["adapter", "lora", "full"], default="adapter")
    p.add_argument("--plm_adapter_rank", type=int, default=32)
    p.add_argument("--freeze_plm_backbone", dest="freeze_plm_backbone", action="store_true")
    p.add_argument("--no_freeze_plm_backbone", dest="freeze_plm_backbone", action="store_false")
    p.set_defaults(freeze_plm_backbone=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save_dir", default="./outputs_teacher")
    p.add_argument("--graph_cache_dir", default=None, help="Persistent on-disk graph cache directory")
    p.add_argument("--precompute_graphs", action="store_true", help="Prebuild all graphs at dataset init")
    p.add_argument("--force_rebuild_graph_cache", action="store_true", help="Ignore existing disk graph cache and rebuild")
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
    p.set_defaults(use_residue_hard_alignment=True)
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

    required_fields = ["train_csv", "valid_csv", "test_csv", "protein_dir"]
    missing = [k for k in required_fields if not merged.get(k)]
    if missing:
        raise ValueError(f"Missing required config fields: {missing}")

    return SimpleNamespace(**merged)


@torch.no_grad()
def build_teacher_cache(model, loader, device):
    model.eval()
    cache = {}
    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        out = model(batch)
        sample_ids = batch.get("sample_id", batch["id"])
        for i, sample_id in enumerate(sample_ids):
            cache[sample_id] = {
                "feature": out["feature"][i].detach().cpu(),
                "logits": out["logits"][i].detach().cpu(),
            }
    return cache


def main():
    args = parse_args()
    # set random seeds for reproducibility
    torch.manual_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    train_ds = TeacherPhosDataset(
        args.train_csv,
        args.protein_dir,
        max_seq_len=args.max_seq_len,
        max_struct_nodes=args.max_struct_nodes,
        kinase_max_seq_len=args.kinase_max_seq_len,
        kinase_truncation_strategy=args.kinase_truncation_strategy,
        kinase_functional_window=args.kinase_functional_window,
        graph_cache_dir=args.graph_cache_dir,
        precompute_graphs=args.precompute_graphs,
        force_rebuild_graph_cache=args.force_rebuild_graph_cache,
    )
    valid_ds = TeacherPhosDataset(
        args.valid_csv,
        args.protein_dir,
        max_seq_len=args.max_seq_len,
        kinase_max_seq_len=args.kinase_max_seq_len,
        kinase_truncation_strategy=args.kinase_truncation_strategy,
        kinase_functional_window=args.kinase_functional_window,
        graph_cache_dir=args.graph_cache_dir,
        precompute_graphs=args.precompute_graphs,
        force_rebuild_graph_cache=args.force_rebuild_graph_cache,
    )
    test_ds = TeacherPhosDataset(
        args.test_csv,
        args.protein_dir,
        max_seq_len=args.max_seq_len,
        kinase_max_seq_len=args.kinase_max_seq_len,
        kinase_truncation_strategy=args.kinase_truncation_strategy,
        kinase_functional_window=args.kinase_functional_window,
        graph_cache_dir=args.graph_cache_dir,
        precompute_graphs=args.precompute_graphs,
        force_rebuild_graph_cache=args.force_rebuild_graph_cache,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_teacher, num_workers=args.num_workers)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_teacher, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_teacher, num_workers=args.num_workers)
    
    print(f"Train samples: {len(train_ds)}, Valid samples: {len(valid_ds)}, Test samples: {len(test_ds)}")
    print("use_residue_hard_alignment:", args.use_residue_hard_alignment)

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
    # requested_device = torch.device(args.device)
    # use_cuda = requested_device.type == "cuda" and torch.cuda.is_available()
    # if use_cuda:
    #     if requested_device.index is not None:
    #         torch.cuda.set_device(requested_device.index)
    #     model = model.to(requested_device)
    #     gpu_count = torch.cuda.device_count()
    #     if gpu_count > 1:
    #         model = torch.nn.DataParallel(model)
    #         print(f"Enabled DataParallel on {gpu_count} GPUs")
    # else:
    #     model = model.to(requested_device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    trainable_params, total_params = count_parameters(model)
    print(
        f"[Teacher] trainable params: {trainable_params:,} / {total_params:,} "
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
        print(f"Initialized Weights & Biases run: {wandb_run.name} (ID: {wandb_run.id})")

    best_auroc = -1.0
    best_path = os.path.join(args.save_dir, "teacher_best.pt")

    for epoch in range(1, args.epochs + 1):
        train_m = run_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            device=args.device,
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
        print(f"[Teacher][Epoch {epoch}] train={train_m} valid={valid_m}")
        if wandb_run is not None:
            wandb_run.log({f"train/{k}": v for k, v in train_m.items()}, step=epoch)
            wandb_run.log({f"valid/{k}": v for k, v in valid_m.items()}, step=epoch)
        if valid_m["auroc"] > best_auroc:
            best_auroc = valid_m["auroc"]
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=args.device))
    # model_to_load.load_state_dict(torch.load(best_path, map_location=requested_device))
    test_m = run_epoch(
        model,
        test_loader,
        optimizer=None,
        device=args.device,
        phase="test",
        use_tqdm=args.use_tqdm,
        use_amp=args.mixed_precision != "none",
        amp_dtype=args.mixed_precision,
    )
    print(f"[Teacher][Test] {test_m}")
    if wandb_run is not None:
        wandb_run.log({f"test/{k}": v for k, v in test_m.items()}, step=args.epochs + 1)
        wandb_run.finish()

    # save distillation cache on train split, which will be used for student training
    cache = build_teacher_cache(model, train_loader, args.device)
    cache_path = os.path.join(args.save_dir, "teacher_cache.pt")
    torch.save(cache, cache_path)
    print(f"Saved teacher cache: {cache_path}")


if __name__ == "__main__":
    main()
