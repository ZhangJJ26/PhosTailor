import importlib.util
from typing import Dict, List, Optional, Tuple

import math
import torch
from torch import nn
import torch.nn.functional as F

PRO_RES_ALIPHATIC = {"A", "I", "L", "M", "V", "G", "P"}
PRO_RES_AROMATIC = {"F", "W", "Y"}
PRO_RES_ACIDIC_CHARGED = {"D", "E"}
PRO_RES_BASIC_CHARGED = {"H", "K", "R"}
AA_ID_TO_SYMBOL = {
    1: "A", 2: "C", 3: "D", 4: "E", 5: "F", 6: "G", 7: "H", 8: "I", 9: "K", 10: "L",
    11: "M", 12: "N", 13: "P", 14: "Q", 15: "R", 16: "S", 17: "T", 18: "V", 19: "W", 20: "Y", 21: "X",
}


def residue_features(residue: str) -> torch.Tensor:
    return torch.tensor(
        [
            1.0 if residue in PRO_RES_ALIPHATIC else 0.0,
            1.0 if residue in PRO_RES_AROMATIC else 0.0,
            1.0 if residue in PRO_RES_ACIDIC_CHARGED else 0.0,
            1.0 if residue in PRO_RES_BASIC_CHARGED else 0.0,
        ],
        dtype=torch.float32,
    )

class GVP(nn.Module):
    def __init__(self, in_scalar: int, in_vector: int, out_scalar: int, out_vector: int, activations: bool = True):
        super().__init__()
        self.in_vector = in_vector
        self.out_vector = out_vector
        self.scalar_linear = nn.Linear(in_scalar + in_vector, out_scalar)
        self.vector_gate = nn.Linear(out_scalar, out_vector)
        self.vector_linear = nn.Linear(in_vector * 3, out_vector * 3)
        self.activations = activations

    def forward(self, scalar: torch.Tensor, vector: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        vec_norm = vector.norm(dim=-1)
        scalar_in = torch.cat([scalar, vec_norm], dim=-1)
        s = self.scalar_linear(scalar_in)
        if self.activations:
            s = F.silu(s)

        if self.in_vector == 0 or self.out_vector == 0:
            v = torch.zeros((scalar.size(0), self.out_vector, 3), device=scalar.device, dtype=scalar.dtype)
            return s, v

        v_flat = vector.reshape(vector.size(0), self.in_vector * 3)
        v = self.vector_linear(v_flat).reshape(vector.size(0), self.out_vector, 3)
        gate = torch.sigmoid(self.vector_gate(s)).unsqueeze(-1)
        v = v * gate
        return s, v


class GVPLayer(nn.Module):
    def __init__(self, node_scalar_dim: int, edge_scalar_dim: int, vector_dim: int):
        super().__init__()
        self.msg_gvp = GVP(
            in_scalar=node_scalar_dim + edge_scalar_dim,
            in_vector=vector_dim + 1,
            out_scalar=node_scalar_dim,
            out_vector=vector_dim,
        )
        self.upd_gvp = GVP(
            in_scalar=node_scalar_dim * 2,
            in_vector=vector_dim * 2,
            out_scalar=node_scalar_dim,
            out_vector=vector_dim,
        )

    def forward(
        self,
        node_scalar: torch.Tensor,
        node_vector: torch.Tensor,
        edge_index: torch.Tensor,
        edge_scalar: torch.Tensor,
        edge_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index
        src_s = node_scalar[src]
        src_v = node_vector[src]
        e_v = edge_vec.unsqueeze(1)
        msg_s, msg_v = self.msg_gvp(
            scalar=torch.cat([src_s, edge_scalar], dim=-1),
            vector=torch.cat([src_v, e_v], dim=1),
        )

        agg_s = torch.zeros_like(node_scalar)
        agg_v = torch.zeros_like(node_vector)
        agg_s.index_add_(0, dst, msg_s)
        agg_v.index_add_(0, dst, msg_v)

        out_s, out_v = self.upd_gvp(
            scalar=torch.cat([node_scalar, agg_s], dim=-1),
            vector=torch.cat([node_vector, agg_v], dim=1),
        )
        return node_scalar + out_s, node_vector + out_v


class BaseStructureEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, edge_dim: int):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.output_dim = hidden_dim

    def _normalize_edge_feat(self, edge_feat: torch.Tensor) -> torch.Tensor:
        cur_dim = edge_feat.size(-1)
        if cur_dim == self.edge_dim:
            return edge_feat
        if cur_dim > self.edge_dim:
            return edge_feat[..., : self.edge_dim]
        pad = torch.zeros(*edge_feat.shape[:-1], self.edge_dim - cur_dim, device=edge_feat.device, dtype=edge_feat.dtype)
        return torch.cat([edge_feat, pad], dim=-1)


class GVPEncoder(BaseStructureEncoder):
    def __init__(self, in_dim: int = 21, hidden_dim: int = 256, edge_dim: int = 14, num_layers: int = 2, vector_dim: int = 8):
        super().__init__(in_dim=in_dim, hidden_dim=hidden_dim, edge_dim=edge_dim)
        self.vector_dim = vector_dim
        self.node_proj = nn.Linear(in_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim // 2)
        self.layers = nn.ModuleList([
            GVPLayer(node_scalar_dim=hidden_dim, edge_scalar_dim=hidden_dim // 2, vector_dim=vector_dim)
            for _ in range(num_layers)
        ])
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim + self.vector_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_index: torch.Tensor,
        edge_feat: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_type: torch.Tensor = None,
        return_nodes: bool = False,
    ) -> torch.Tensor:
        del edge_type
        node_scalar = self.node_proj(node_feat)
        node_vector = torch.zeros((node_feat.size(0), self.vector_dim, 3), device=node_feat.device, dtype=node_feat.dtype)
        edge_scalar = self.edge_proj(self._normalize_edge_feat(edge_feat))

        for layer in self.layers:
            node_scalar, node_vector = layer(node_scalar, node_vector, edge_index, edge_scalar, edge_vec)

        node_repr = self.readout(torch.cat([node_scalar, node_vector.norm(dim=-1)], dim=-1))
        if return_nodes:
            return node_repr
        return node_repr.mean(dim=0)


class GCNLayer(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int):
        super().__init__()
        self.msg = nn.Linear(hidden_dim + edge_dim, hidden_dim)
        self.upd = nn.Sequential(nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_feat: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        msg = self.msg(torch.cat([x[src], edge_feat], dim=-1))
        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, msg)

        deg = torch.zeros((x.size(0),), device=x.device, dtype=x.dtype)
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        deg = deg.clamp(min=1.0).unsqueeze(-1)
        agg = agg / deg
        return x + self.upd(agg)


class GCNEncoder(BaseStructureEncoder):
    def __init__(self, in_dim: int = 21, hidden_dim: int = 256, edge_dim: int = 14, num_layers: int = 2):
        super().__init__(in_dim=in_dim, hidden_dim=hidden_dim, edge_dim=edge_dim)
        self.node_proj = nn.Linear(in_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)
        self.layers = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.readout = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, node_feat, edge_index, edge_feat, edge_vec, edge_type=None, return_nodes: bool = False):
        del edge_vec, edge_type
        x = self.node_proj(node_feat)
        e = self.edge_proj(self._normalize_edge_feat(edge_feat))
        for layer in self.layers:
            x = layer(x, edge_index, e)
        node_repr = self.readout(x)
        if return_nodes:
            return node_repr
        return node_repr.mean(dim=0)


class GATLayer(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim, bias=False)
        self.attn = nn.Linear(hidden_dim * 3, 1, bias=False)
        self.upd = nn.Sequential(nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_feat: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        h = self.proj(x)
        e = self.edge_proj(edge_feat)
        logits = F.leaky_relu(self.attn(torch.cat([h[src], h[dst], e], dim=-1)).squeeze(-1), negative_slope=0.2)

        max_per_dst = torch.full((x.size(0),), float("-inf"), device=x.device, dtype=x.dtype)
        max_per_dst.scatter_reduce_(0, dst, logits, reduce="amax", include_self=True)
        attn = torch.exp(logits - max_per_dst[dst])
        denom = torch.zeros((x.size(0),), device=x.device, dtype=x.dtype)
        denom.index_add_(0, dst, attn)
        alpha = attn / denom[dst].clamp(min=1e-6)

        msg = (h[src] + e) * alpha.unsqueeze(-1)
        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, msg)
        return x + self.upd(agg)


class GATEncoder(BaseStructureEncoder):
    def __init__(self, in_dim: int = 21, hidden_dim: int = 256, edge_dim: int = 14, num_layers: int = 2):
        super().__init__(in_dim=in_dim, hidden_dim=hidden_dim, edge_dim=edge_dim)
        self.node_proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList([GATLayer(hidden_dim, edge_dim) for _ in range(num_layers)])
        self.readout = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, node_feat, edge_index, edge_feat, edge_vec, edge_type=None, return_nodes: bool = False):
        del edge_vec, edge_type
        x = self.node_proj(node_feat)
        e = self._normalize_edge_feat(edge_feat)
        for layer in self.layers:
            x = layer(x, edge_index, e)
        node_repr = self.readout(x)
        if return_nodes:
            return node_repr
        return node_repr.mean(dim=0)


class RGCNLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_relations: int):
        super().__init__()
        self.rel_linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_relations)])
        self.self_loop = nn.Linear(hidden_dim, hidden_dim)
        self.upd = nn.Sequential(nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.num_relations = num_relations

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        agg = torch.zeros_like(x)
        for rel in range(self.num_relations):
            mask = edge_type == rel
            if not torch.any(mask):
                continue
            s = src[mask]
            d = dst[mask]
            msg = self.rel_linears[rel](x[s])
            agg.index_add_(0, d, msg)

        deg = torch.zeros((x.size(0),), device=x.device, dtype=x.dtype)
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        agg = agg / deg.clamp(min=1.0).unsqueeze(-1)
        out = self.self_loop(x) + agg
        return x + self.upd(out)


class RGCNEncoder(BaseStructureEncoder):
    def __init__(self, in_dim: int = 21, hidden_dim: int = 256, edge_dim: int = 14, num_layers: int = 2, num_relations: int = 3):
        super().__init__(in_dim=in_dim, hidden_dim=hidden_dim, edge_dim=edge_dim)
        self.node_proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList([RGCNLayer(hidden_dim, num_relations=num_relations) for _ in range(num_layers)])
        self.readout = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, node_feat, edge_index, edge_feat, edge_vec, edge_type=None, return_nodes: bool = False):
        del edge_feat, edge_vec
        if edge_type is None:
            edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=edge_index.device)
        x = self.node_proj(node_feat)
        for layer in self.layers:
            x = layer(x, edge_index, edge_type)
        node_repr = self.readout(x)
        if return_nodes:
            return node_repr
        return node_repr.mean(dim=0)


def build_structure_encoder(
    encoder_type: str = "gvp",
    in_dim: int = 21,
    hidden_dim: int = 256,
    edge_dim: int = 14,
    num_layers: int = 2,
    vector_dim: int = 8,
    num_relations: int = 3,
) -> nn.Module:
    encoder_type = encoder_type.lower()
    if encoder_type == "gvp":
        return GVPEncoder(in_dim=in_dim, hidden_dim=hidden_dim, edge_dim=edge_dim, num_layers=num_layers, vector_dim=vector_dim)
    if encoder_type == "gcn":
        return GCNEncoder(in_dim=in_dim, hidden_dim=hidden_dim, edge_dim=edge_dim, num_layers=num_layers)
    if encoder_type == "gat":
        return GATEncoder(in_dim=in_dim, hidden_dim=hidden_dim, edge_dim=edge_dim, num_layers=num_layers)
    if encoder_type == "rgcn":
        return RGCNEncoder(in_dim=in_dim, hidden_dim=hidden_dim, edge_dim=edge_dim, num_layers=num_layers, num_relations=num_relations)
    raise ValueError(f"Unknown structure encoder type: {encoder_type}")


class SequenceEncoder(nn.Module):
    def __init__(self, vocab_size: int = 32, emb_dim: int = 320):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.proj = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.GELU(), nn.Linear(emb_dim, emb_dim))
        self.output_dim = emb_dim

    def forward(self, tokens: torch.Tensor, return_residue: bool = False):
        mask = (tokens != 0).unsqueeze(-1)
        x = self.embedding(tokens)
        x = x * mask
        denom = mask.sum(dim=1).clamp(min=1)
        pooled = x.sum(dim=1) / denom
        graph_feature = self.proj(pooled)
        if return_residue:
            return {"graph_feature": graph_feature, "residue_feature": x}
        return graph_feature


class AdapterBlock(nn.Module):
    def __init__(self, hidden_dim: int, rank: int = 32, dropout: float = 0.1):
        super().__init__()
        self.down = nn.Linear(hidden_dim, rank)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(rank, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.dropout(self.act(self.down(x))))


class PLMSequenceEncoder(nn.Module):
    """ESM2-650M sequence encoder with lightweight projection and adapter/LoRA tuning."""

    def __init__(
        self,
        emb_dim: int = 320,
        plm_model_name: str = "facebook/esm2_t33_650M_UR50D",
        tuning_method: str = "adapter",  # {"adapter", "lora", "full"}
        adapter_rank: int = 32,
        freeze_backbone: bool = True,
        gradient_checkpointing: bool = True,
    ):
        super().__init__()
        from transformers.models.esm.modeling_esm import EsmModel

        self.backbone = EsmModel.from_pretrained(plm_model_name)
        self.hidden_dim = int(self.backbone.config.hidden_size)
        self.output_dim = emb_dim
        self.tuning_method = tuning_method
        self.adapter = None

        if tuning_method == "adapter":
            self.adapter = AdapterBlock(self.hidden_dim, rank=adapter_rank)
        elif tuning_method == "lora":
            # print("Using LoRA tuning for PLM backbone...")
            has_peft = importlib.util.find_spec("peft") is not None
            if not has_peft:
                raise ValueError("tuning_method='lora' requires package `peft`.")
            from peft import LoraConfig, TaskType, get_peft_model

            lora_config = LoraConfig(
                r=adapter_rank,
                lora_alpha=adapter_rank * 2,
                target_modules=["query", "key", "value", "dense"],
                lora_dropout=0.1,
                bias="none",
                task_type=TaskType.FEATURE_EXTRACTION,
            )
            self.backbone = get_peft_model(self.backbone, lora_config)
        elif tuning_method != "full":
            raise ValueError(f"Unknown tuning_method: {tuning_method}")

        if freeze_backbone and tuning_method != "full":
            for param in self.backbone.parameters():
                param.requires_grad = False
            if tuning_method == "lora":
                for name, param in self.backbone.named_parameters():
                    if "lora_" in name:
                        param.requires_grad = True

        enable_gc = gradient_checkpointing and any(p.requires_grad for p in self.backbone.parameters())
        if enable_gc and hasattr(self.backbone, "gradient_checkpointing_enable"):
            try:
                # Non-reentrant checkpointing does not require integer-token
                # inputs to have requires_grad=True and correctly preserves
                # gradients for trainable LoRA parameters in a frozen backbone.
                self.backbone.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                # Compatibility path for older Transformers / PEFT releases.
                self.backbone.gradient_checkpointing_enable()
                if hasattr(self.backbone, "enable_input_require_grads"):
                    self.backbone.enable_input_require_grads()
            if hasattr(self.backbone, "config") and hasattr(self.backbone.config, "use_cache"):
                self.backbone.config.use_cache = False

        self.proj = nn.Sequential(
            nn.Linear(self.hidden_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, tokens: torch.Tensor, return_residue: bool = False):
        attention_mask = (tokens != 0).long()
        x = self.backbone(input_ids=tokens, attention_mask=attention_mask).last_hidden_state
        if self.adapter is not None:
            x = x + self.adapter(x)
        mask = attention_mask.unsqueeze(-1).to(x.dtype)
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled = (x * mask).sum(dim=1) / denom
        graph_feature = self.proj(pooled)
        if return_residue:
            return {"graph_feature": graph_feature, "residue_feature": x}
        return graph_feature


def build_sequence_encoder(
    encoder_type: str = "simple",
    seq_dim: int = 320,
    plm_model_name: str = "facebook/esm2_t33_650M_UR50D",
    plm_tuning_method: str = "adapter",
    plm_adapter_rank: int = 32,
    freeze_plm_backbone: bool = True,
    plm_gradient_checkpointing: bool = True,
) -> nn.Module:
    if encoder_type == "simple":
        return SequenceEncoder(emb_dim=seq_dim)
    if encoder_type == "plm":
        return PLMSequenceEncoder(
            emb_dim=seq_dim,
            plm_model_name=plm_model_name,
            tuning_method=plm_tuning_method,
            adapter_rank=plm_adapter_rank,
            freeze_backbone=freeze_plm_backbone,
            gradient_checkpointing=plm_gradient_checkpointing,
        )
    raise ValueError(f"Unknown sequence encoder type: {encoder_type}")


class CompassPTMSequenceEncoder(nn.Module):
    """Wrapper that loads a COMPASS-PTM checkpoint and exposes sequence-style outputs."""

    def __init__(
        self,
        module_path: str,
        checkpoint: str,
        model_checkpoint: str = "facebook/esm2_t6_8M_UR50D",
        mode: str = "lora",
        seq_dim: int = 320,
        map_location: Optional[str] = None,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        spec = importlib.util.spec_from_file_location("compass_ptm_module", module_path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load COMPASS-PTM module from: {module_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "create_model_trans_bias"):
            raise ValueError("COMPASS-PTM module must expose `create_model_trans_bias`.")

        self.model = mod.create_model_trans_bias(mode=mode, model_checkpoint=model_checkpoint).to(map_location or "cpu")
        state_dict = torch.load(checkpoint, map_location=map_location or "cpu")
        self.model.load_state_dict(state_dict, strict=False)
        if freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False
            # keep LoRA adapters trainable (same behavior as PLMSequenceEncoder when using LoRA)
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    param.requires_grad = True
        self.output_dim = seq_dim
        

    def forward(self, tokens: torch.Tensor, return_residue: bool = False, sequences: Optional[List[str]] = None):
        attention_mask = (tokens != 0).long()
        protein_sequences = sequences if sequences is not None else [""] * tokens.size(0)
        x, attention_mask = self.model(tokens, attention_mask, protein_sequences)
        if isinstance(x, dict):
            x = x.get("residue_feature", x.get("last_hidden_state", None))
        if x is None:
            raise ValueError("COMPASS-PTM encoder did not return residue-level features.")
        if return_residue:
            mask = attention_mask.unsqueeze(-1).to(x.dtype)
            denom = mask.sum(dim=1).clamp(min=1.0)
            pooled = (x * mask).sum(dim=1) / denom
            return {"graph_feature": pooled, "residue_feature": x}
        return x.mean(dim=1)


class FusionNetwork_two_fusion(nn.Module):
    """Teacher: gated seq-struct fusion (substrate/kinase) + residue-aware gated fusion."""

    def __init__(self, seq_dim: int = 320, struct_dim: int = 256, hidden_dim: int = 320, window_size: int = 15):
        super().__init__()
        self.window_size = window_size
        self.output_dim = hidden_dim
        self.a = nn.Parameter(torch.tensor([1.0, 1.0, 1.0, 1.0]))
        self.a_3 = nn.Parameter(torch.tensor([1.0, 1.0, 1.0, 1.0]))
        self._a = nn.Parameter(torch.tensor([1.0, 1.0, 1.0, 1.0]))

        embed_dim = seq_dim + struct_dim
        self.gated_feature_composer = nn.Sequential(
            nn.BatchNorm1d(embed_dim), nn.ReLU(), nn.Linear(embed_dim, hidden_dim)
        )
        self.res_info_composer = nn.Sequential(
            nn.BatchNorm1d(embed_dim), nn.ReLU(), nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, hidden_dim)
        )
        self.phos_site_emb = nn.Embedding(1, embed_dim)

        self.gated_feature_composer_3 = nn.Sequential(
            nn.BatchNorm1d(embed_dim), nn.ReLU(), nn.Linear(embed_dim, hidden_dim)
        )
        self.res_info_composer_3 = nn.Sequential(
            nn.BatchNorm1d(embed_dim), nn.ReLU(), nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, hidden_dim)
        )

        _embed_dim = hidden_dim * 2 + 4
        self._gated_feature_composer = nn.Sequential(
            nn.BatchNorm1d(_embed_dim), nn.ReLU(), nn.Linear(_embed_dim, hidden_dim)
        )
        self._res_info_composer = nn.Sequential(
            nn.BatchNorm1d(_embed_dim), nn.ReLU(), nn.Linear(_embed_dim, _embed_dim), nn.ReLU(), nn.Linear(_embed_dim, hidden_dim)
        )

    @staticmethod
    def _apply_gated_fusion(gf1: torch.Tensor, gf2: torch.Tensor, gate: nn.Module, info: nn.Module, alpha: torch.Tensor) -> torch.Tensor:
        graph_feature = torch.cat([gf1, gf2], dim=-1)
        batch_size, sequence_length, num_features = graph_feature.size()
        graph_feature = graph_feature.reshape(batch_size * sequence_length, num_features)
        f1 = gate(graph_feature).view(batch_size, sequence_length, -1)
        f2 = info(graph_feature).view(batch_size, sequence_length, -1)
        return torch.sigmoid(f1) * gf1 * alpha[0] + f2 * alpha[1]

    def forward(
        self,
        substrate_seq_window: torch.Tensor,
        substrate_struct_window: torch.Tensor,
        kinase_seq_window: torch.Tensor,
        kinase_struct_window: torch.Tensor,
        substrate_residue_prop: torch.Tensor,
    ) -> torch.Tensor:
        graph_feature = torch.cat([substrate_seq_window, substrate_struct_window], dim=-1)
        graph_feature[:, self.window_size // 2, :] += self.phos_site_emb.weight[0][None, :]
        batch_size, sequence_length, num_features = graph_feature.size()
        flat = graph_feature.reshape(batch_size * sequence_length, num_features)
        f1 = self.gated_feature_composer(flat).view(batch_size, sequence_length, -1)
        f2 = self.res_info_composer(flat).view(batch_size, sequence_length, -1)
        graph_feature_1 = torch.sigmoid(f1) * substrate_seq_window * self.a[0] + f2 * self.a[1]
        graph_feature_2 = self._apply_gated_fusion(
            kinase_seq_window, kinase_struct_window, self.gated_feature_composer_3, self.res_info_composer_3, self.a_3
        )
        _graph_feature = self._apply_gated_fusion(
            graph_feature_1, torch.cat([graph_feature_2, substrate_residue_prop], dim=-1),
            self._gated_feature_composer, self._res_info_composer, self._a
        )
        return _graph_feature.sum(dim=1)


class TeacherModel(nn.Module):
    def __init__(
        self,
        seq_dim: int = 320,
        struct_dim: int = 256,
        rgcn_layers: int = 2,
        structure_encoder_type: str = "gvp",
        structure_edge_dim: int = 14,
        structure_num_relations: int = 3,
        sequence_encoder_type: str = "simple",
        substrate_sequence_encoder_type: Optional[str] = None,
        plm_model_name: str = "facebook/esm2_t33_650M_UR50D",
        plm_tuning_method: str = "adapter",
        plm_adapter_rank: int = 32,
        freeze_plm_backbone: bool = True,
        plm_gradient_checkpointing: bool = True,
        use_residue_hard_alignment: bool = False,
        compass_ptm_module_path: Optional[str] = None,
        compass_ptm_checkpoint: Optional[str] = None,
        compass_ptm_model_checkpoint: str = "facebook/esm2_t6_8M_UR50D",
        compass_ptm_mode: str = "lora",
    ):
        super().__init__()
        self.use_residue_hard_alignment = use_residue_hard_alignment
        substrate_sequence_encoder_type = substrate_sequence_encoder_type or sequence_encoder_type
        self.use_separate_substrate_sequence_model = False
        self.sequence_model = build_sequence_encoder(
            encoder_type=sequence_encoder_type,
            seq_dim=seq_dim,
            plm_model_name=plm_model_name,
            plm_tuning_method=plm_tuning_method,
            plm_adapter_rank=plm_adapter_rank,
            freeze_plm_backbone=freeze_plm_backbone,
            plm_gradient_checkpointing=plm_gradient_checkpointing,
        )
        if substrate_sequence_encoder_type == "compass-ptm":
            if not compass_ptm_module_path or not compass_ptm_checkpoint:
                raise ValueError("`compass_ptm_module_path` and `compass_ptm_checkpoint` are required for compass-ptm.")
            self.substrate_sequence_model = CompassPTMSequenceEncoder(
                module_path=compass_ptm_module_path,
                checkpoint=compass_ptm_checkpoint,
                model_checkpoint=compass_ptm_model_checkpoint,
                mode=compass_ptm_mode,
                seq_dim=seq_dim,
                map_location="cpu",
                freeze_backbone=freeze_plm_backbone,
            )
            self.use_separate_substrate_sequence_model = True
        elif substrate_sequence_encoder_type != sequence_encoder_type:
            self.substrate_sequence_model = build_sequence_encoder(
                encoder_type=substrate_sequence_encoder_type,
                seq_dim=seq_dim,
                plm_model_name=plm_model_name,
                plm_tuning_method=plm_tuning_method,
                plm_adapter_rank=plm_adapter_rank,
                freeze_plm_backbone=freeze_plm_backbone,
                plm_gradient_checkpointing=plm_gradient_checkpointing,
            )
            self.use_separate_substrate_sequence_model = True
        else:
            # Keep old checkpoint compatibility: when substrate uses same encoder type,
            # reuse sequence_model without registering a second module namespace.
            self.substrate_sequence_model = None
        self.structure_model = build_structure_encoder(
            encoder_type=structure_encoder_type,
            in_dim=21,
            hidden_dim=struct_dim,
            edge_dim=structure_edge_dim,
            num_layers=rgcn_layers,
            vector_dim=8,
            num_relations=structure_num_relations,
        )
        print("seq_dim:", seq_dim, "struct_dim:", struct_dim, "hidden_dim:", seq_dim)
        self.substrate_pre_window_fuse = nn.Sequential(
            nn.Linear(seq_dim + struct_dim, seq_dim),
            nn.GELU(),
            nn.Linear(seq_dim, seq_dim),
        )
        self.fusion = FusionNetwork_two_fusion(seq_dim=seq_dim, struct_dim=struct_dim, hidden_dim=seq_dim)
        self.classifier = nn.Linear(self.fusion.output_dim, 1)

    @staticmethod
    def _build_residue_property_window(tokens: torch.Tensor, positions: torch.Tensor, window_size: int) -> torch.Tensor:
        batch_size = tokens.size(0)
        half = window_size // 2
        windows = []
        for i in range(batch_size):
            center = int(positions[i].item())
            one = []
            for offset in range(-half, half + 1):
                idx = center + offset
                aa_id = int(tokens[i, idx].item()) if 0 <= idx < tokens.size(1) else 0
                aa = AA_ID_TO_SYMBOL.get(aa_id, "X")
                one.append(residue_features(aa).to(tokens.device))
            windows.append(torch.stack(one, dim=0))
        return torch.stack(windows, dim=0)

    @staticmethod
    def _slice_sequence_window(residue_feature: torch.Tensor, positions: torch.Tensor, window_size: int) -> torch.Tensor:
        batch_size, seq_len, dim = residue_feature.shape
        half = window_size // 2
        out = torch.zeros((batch_size, window_size, dim), dtype=residue_feature.dtype, device=residue_feature.device)
        for i in range(batch_size):
            center = int(positions[i].item())
            for j, offset in enumerate(range(-half, half + 1)):
                idx = center + offset
                if 0 <= idx < seq_len:
                    out[i, j] = residue_feature[i, idx]
        return out

    @staticmethod
    def _broadcast_global_sequence(residue_feature: torch.Tensor, tokens: torch.Tensor, window_size: int) -> torch.Tensor:
        """Pool full-length sequence representation to one vector and broadcast to window."""
        mask = (tokens != 0).unsqueeze(-1).to(residue_feature.dtype)
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled = (residue_feature * mask).sum(dim=1) / denom
        return pooled.unsqueeze(1).expand(-1, window_size, -1).contiguous()

    @staticmethod
    def _align_structure_to_sequence_hard(
        node_repr: torch.Tensor,
        residue_letters: List[str],
        sequence: str,
        token_len: int,
    ) -> Optional[torch.Tensor]:
        """
        Hard-align structure residues to sequence residues via global alignment (Needleman-Wunsch),
        then place matched structure node features onto token coordinates (offset by +1 for CLS).
        """
        if token_len <= 0:
            return None
        seq = (sequence or "").upper()
        if not seq:
            return None
        struct = "".join(residue_letters).upper()
        if not struct:
            return None

        n, m = len(struct), len(seq)
        score = [[0] * (m + 1) for _ in range(n + 1)]
        trace = [[0] * (m + 1) for _ in range(n + 1)]  # 0 diag, 1 up, 2 left
        gap = -1
        mismatch = -1
        match = 2

        for i in range(1, n + 1):
            score[i][0] = i * gap
            trace[i][0] = 1
        for j in range(1, m + 1):
            score[0][j] = j * gap
            trace[0][j] = 2

        for i in range(1, n + 1):
            si = struct[i - 1]
            for j in range(1, m + 1):
                sj = seq[j - 1]
                diag = score[i - 1][j - 1] + (match if si == sj else mismatch)
                up = score[i - 1][j] + gap
                left = score[i][j - 1] + gap
                best = max(diag, up, left)
                score[i][j] = best
                trace[i][j] = 0 if best == diag else (1 if best == up else 2)

        aligned = torch.zeros((token_len, node_repr.size(-1)), dtype=node_repr.dtype, device=node_repr.device)
        count = torch.zeros((token_len,), dtype=node_repr.dtype, device=node_repr.device)

        i, j = n, m
        while i > 0 or j > 0:
            t = trace[i][j] if i >= 0 and j >= 0 else 0
            if i > 0 and j > 0 and t == 0:
                token_idx = j  # shift by +1 for CLS token at index 0
                if 0 <= token_idx < token_len:
                    aligned[token_idx] += node_repr[i - 1]
                    count[token_idx] += 1.0
                i -= 1
                j -= 1
            elif i > 0 and (j == 0 or t == 1):
                i -= 1
            else:
                j -= 1

        valid = count > 0
        if not bool(valid.any()):
            return None
        aligned[valid] = aligned[valid] / count[valid].unsqueeze(-1)
        return aligned

    @staticmethod
    def _resize_node_repr(node_repr: torch.Tensor, target_len: int) -> torch.Tensor:
        """Align variable-length structure node features to sequence length."""
        if target_len <= 0:
            return node_repr.new_zeros((0, node_repr.size(-1)))
        if node_repr.size(0) == target_len:
            return node_repr
        resized = F.interpolate(
            node_repr.transpose(0, 1).unsqueeze(0),
            size=target_len,
            mode="linear",
            align_corners=False,
        )
        return resized.squeeze(0).transpose(0, 1).contiguous()

    def encode_structure_batch(
        self,
        graphs: List,
        device: torch.device,
        target_len: int,
        window_size: int,
        positions: torch.Tensor = None,
        raw_sequences: Optional[List[str]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        full_feats = []
        window_feats = []
        for idx, g in enumerate(graphs):
            node_feat = g.node_feat.to(device)
            edge_index = g.edge_index.to(device)
            edge_feat = g.edge_feat.to(device)
            edge_vec = g.edge_vec.to(device)
            edge_type = g.edge_type.to(device) if hasattr(g, "edge_type") else None
            node_repr = self.structure_model(node_feat, edge_index, edge_feat, edge_vec, edge_type=edge_type, return_nodes=True)
            aligned_full = None
            if self.use_residue_hard_alignment and raw_sequences is not None:
                aligned_full = self._align_structure_to_sequence_hard(
                    node_repr=node_repr,
                    residue_letters=getattr(g, "residue_letters", []),
                    sequence=raw_sequences[idx],
                    token_len=target_len,
                )
            if aligned_full is None:
                aligned_full = self._resize_node_repr(node_repr, target_len)
            full_feats.append(aligned_full)
            if positions is None:
                center = aligned_full.size(0) // 2
            else:
                center = int(positions[idx].item())
            win = self._slice_sequence_window(
                aligned_full.unsqueeze(0),
                torch.tensor([center], device=device, dtype=torch.long),
                window_size,
            ).squeeze(0)
            window_feats.append(win)
        return torch.stack(full_feats, dim=0), torch.stack(window_feats, dim=0)

    def forward(self, batch: Dict) -> Dict[str, torch.Tensor]:
        device = batch["substrate_tokens"].device
        window_size = self.fusion.window_size
        substrate_encoder = self.substrate_sequence_model if self.use_separate_substrate_sequence_model else self.sequence_model
        if isinstance(substrate_encoder, CompassPTMSequenceEncoder):
            sub_seq_out = self.substrate_sequence_model(
                batch["substrate_tokens"],
                return_residue=True,
                sequences=batch.get("substrate_sequence"),
            )
        else:
            sub_seq_out = substrate_encoder(batch["substrate_tokens"], return_residue=True)
        kin_seq_out = self.sequence_model(batch["kinase_tokens"], return_residue=True)
        positions = batch["position"].to(device).long()
        sub_struct_full, sub_struct_window = self.encode_structure_batch(
            batch["substrate_graph"],
            device,
            target_len=sub_seq_out["residue_feature"].size(1),
            window_size=window_size,
            positions=positions,
            raw_sequences=batch.get("substrate_sequence"),
        )
        sub_pre_fused = self.substrate_pre_window_fuse(
            torch.cat([sub_seq_out["residue_feature"], sub_struct_full], dim=-1)
        )
        sub_seq_window = self._slice_sequence_window(sub_pre_fused, positions, window_size)
        kin_struct_full, _ = self.encode_structure_batch(
            batch["kinase_graph"],
            device,
            target_len=kin_seq_out["residue_feature"].size(1),
            window_size=window_size,
            positions=None,
            raw_sequences=batch.get("kinase_sequence"),
        )
        kin_seq_window = self._broadcast_global_sequence(
            kin_seq_out["residue_feature"],
            batch["kinase_tokens"],
            window_size,
        )
        kin_struct_window = self._broadcast_global_sequence(
            kin_struct_full,
            batch["kinase_tokens"],
            window_size,
        )
        residue_prop_window = self._build_residue_property_window(batch["substrate_tokens"], positions, window_size)
        feature = self.fusion(sub_seq_window, sub_struct_window, kin_seq_window, kin_struct_window, residue_prop_window)
        logits = self.classifier(feature)
        return {"feature": feature, "logits": logits}


class FusionNetwork_distillation(nn.Module):
    """Student gated fusion with dummy structure branch + residue-aware fusion."""

    def __init__(self, seq_dim: int = 320, struct_dim: int = 512, hidden_dim: int = 320, window_size: int = 15):
        super().__init__()
        self.window_size = window_size
        self.output_dim = hidden_dim
        self.a = nn.Parameter(torch.tensor([1.0, 1.0, 1.0, 1.0]))
        self._a = nn.Parameter(torch.tensor([1.0, 1.0, 1.0, 1.0]))

        embed_dim = seq_dim + struct_dim
        self.gated_feature_composer = nn.Sequential(
            nn.BatchNorm1d(embed_dim), nn.ReLU(), nn.Linear(embed_dim, hidden_dim)
        )
        self.res_info_composer = nn.Sequential(
            nn.BatchNorm1d(embed_dim), nn.ReLU(), nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, hidden_dim)
        )
        self.phos_site_emb = nn.Embedding(1, embed_dim)

        _embed_dim = hidden_dim * 2 + 4
        self._gated_feature_composer = nn.Sequential(
            nn.BatchNorm1d(_embed_dim), nn.ReLU(), nn.Linear(_embed_dim, hidden_dim)
        )
        self._res_info_composer = nn.Sequential(
            nn.BatchNorm1d(_embed_dim), nn.ReLU(), nn.Linear(_embed_dim, _embed_dim), nn.ReLU(), nn.Linear(_embed_dim, hidden_dim)
        )

    @staticmethod
    def _apply_gated_fusion(gf1: torch.Tensor, gf2: torch.Tensor, gate: nn.Module, info: nn.Module, alpha: torch.Tensor) -> torch.Tensor:
        graph_feature = torch.cat([gf1, gf2], dim=-1)
        batch_size, sequence_length, num_features = graph_feature.size()
        graph_feature = graph_feature.reshape(batch_size * sequence_length, num_features)
        f1 = gate(graph_feature).view(batch_size, sequence_length, -1)
        f2 = info(graph_feature).view(batch_size, sequence_length, -1)
        return torch.sigmoid(f1) * gf1 * alpha[0] + f2 * alpha[1]

    def forward(self, sub_seq_window: torch.Tensor, kin_seq_window: torch.Tensor, residue_prop_window: torch.Tensor) -> torch.Tensor:
        dummy_struct = torch.zeros(
            (sub_seq_window.size(0), self.window_size, self.phos_site_emb.embedding_dim - sub_seq_window.size(-1)),
            device=sub_seq_window.device,
            dtype=sub_seq_window.dtype,
        )
        base_feature = torch.cat([sub_seq_window, dummy_struct], dim=-1)
        base_feature[:, self.window_size // 2, :] += self.phos_site_emb.weight[0][None, :]
        batch_size, sequence_length, num_features = base_feature.size()
        flat = base_feature.reshape(batch_size * sequence_length, num_features)
        f1 = self.gated_feature_composer(flat).view(batch_size, sequence_length, -1)
        f2 = self.res_info_composer(flat).view(batch_size, sequence_length, -1)
        graph_feature = torch.sigmoid(f1) * sub_seq_window * self.a[0] + f2 * self.a[1]
        fused = self._apply_gated_fusion(
            graph_feature, torch.cat([kin_seq_window, residue_prop_window], dim=-1),
            self._gated_feature_composer, self._res_info_composer, self._a
        )
        return fused.sum(dim=1)


class StudentModel(nn.Module):
    def __init__(
        self,
        seq_dim: int = 320,
        sequence_encoder_type: str = "simple",
        plm_model_name: str = "facebook/esm2_t33_650M_UR50D",
        plm_tuning_method: str = "adapter",
        plm_adapter_rank: int = 32,
        freeze_plm_backbone: bool = True,
        plm_gradient_checkpointing: bool = True,
    ):
        super().__init__()
        self.sequence_model = build_sequence_encoder(
            encoder_type=sequence_encoder_type,
            seq_dim=seq_dim,
            plm_model_name=plm_model_name,
            plm_tuning_method=plm_tuning_method,
            plm_adapter_rank=plm_adapter_rank,
            freeze_plm_backbone=freeze_plm_backbone,
            plm_gradient_checkpointing=plm_gradient_checkpointing,
        )
        self.fuse = FusionNetwork_distillation(seq_dim=seq_dim, struct_dim=512, hidden_dim=seq_dim, window_size=15)
        self.classifier = nn.Linear(seq_dim, 1)
        self.output_dim = seq_dim

    def forward(self, batch: Dict) -> Dict[str, torch.Tensor]:
        sub_seq_out = self.sequence_model(batch["substrate_tokens"], return_residue=True)
        kin_seq_out = self.sequence_model(batch["kinase_tokens"], return_residue=True)
        # Student substrate input is already peptide-level (15aa window);
        # always use the peptide center instead of dataset-provided global position.
        positions = torch.full(
            (batch["substrate_tokens"].size(0),),
            fill_value=sub_seq_out["residue_feature"].size(1) // 2,
            device=batch["substrate_tokens"].device,
            dtype=torch.long,
        )
        window_size = self.fuse.window_size
        sub_seq_window = TeacherModel._slice_sequence_window(sub_seq_out["residue_feature"], positions, window_size)
        kin_seq_window = TeacherModel._broadcast_global_sequence(
            kin_seq_out["residue_feature"],
            batch["kinase_tokens"],
            window_size,
        )
        residue_prop_window = TeacherModel._build_residue_property_window(batch["substrate_tokens"], positions, window_size)
        feature = self.fuse(sub_seq_window, kin_seq_window, residue_prop_window)
        logits = self.classifier(feature)
        return {"feature": feature, "logits": logits}


class DistillationLoss(nn.Module):
    """Robust KD loss for binary / multi-label distillation.

    Backward compatible with legacy call order while supporting:
    - hard BCE loss
    - logit KD (temperature-scaled BCE)
    - optional feature KD
    - optional uncertainty/sample weighting
    - ablation via ``loss_opt``

    Note:
        ``allow_dim_truncation`` is only for temporary compatibility with old
        experiments. It is not recommended for formal experiments.
    """

    _VALID_FEATURE_LOSS = {"cosine", "mse", "cosine_mse", "none"}
    _VALID_LOSS_TERMS = {"hard_loss", "logits_loss", "feature_loss"}

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.5,
        temperature: float = 2.0,
        loss_opt="all",
        feature_loss: str = "cosine",
        allow_dim_truncation: bool = False,
        normalize_feature_for_mse: bool = True,
        pos_weight=None,
        use_uncertainty_weighting: bool = False,
        uncertainty_temperature: float = 1.0,
        uncertainty_min_weight: float = 0.3,
        uncertainty_warmup_epochs: int = 0,
        enable_label_aware_kd: bool = False,
        reverse_suppression_weight: float = 0.5,
        reverse_suppression_gamma: float = 1.0,
        reverse_suppression_warmup_epochs: int = 0,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if beta < 0:
            raise ValueError(f"beta must be >= 0, got {beta}")
        if feature_loss not in self._VALID_FEATURE_LOSS:
            raise ValueError(f"feature_loss must be one of {self._VALID_FEATURE_LOSS}, got {feature_loss}")
        if not (0 <= uncertainty_min_weight <= 1):
            raise ValueError(f"uncertainty_min_weight must be in [0,1], got {uncertainty_min_weight}")
        if uncertainty_temperature <= 0:
            raise ValueError(f"uncertainty_temperature must be > 0, got {uncertainty_temperature}")
        if reverse_suppression_weight < 0:
            raise ValueError(f"reverse_suppression_weight must be >= 0, got {reverse_suppression_weight}")
        if reverse_suppression_gamma < 0:
            raise ValueError(f"reverse_suppression_gamma must be >= 0, got {reverse_suppression_gamma}")

        self.alpha = alpha
        self.beta = beta
        self.temperature = temperature
        self.loss_opt = loss_opt
        self.enabled_losses = self._parse_loss_opt(loss_opt)
        self.feature_loss = feature_loss
        self.allow_dim_truncation = allow_dim_truncation
        self.normalize_feature_for_mse = normalize_feature_for_mse
        self.pos_weight = pos_weight
        self.use_uncertainty_weighting = use_uncertainty_weighting
        self.uncertainty_temperature = uncertainty_temperature
        self.uncertainty_min_weight = uncertainty_min_weight
        self.uncertainty_warmup_epochs = uncertainty_warmup_epochs
        self.enable_label_aware_kd = enable_label_aware_kd
        self.reverse_suppression_weight = reverse_suppression_weight
        self.reverse_suppression_gamma = reverse_suppression_gamma
        self.reverse_suppression_warmup_epochs = reverse_suppression_warmup_epochs

    def _parse_loss_opt(self, loss_opt):
        if isinstance(loss_opt, str):
            opt = loss_opt.strip()
            if opt == "all":
                return set(self._VALID_LOSS_TERMS)
            if opt == "none" or opt == "":
                return set()
            terms = [x.strip() for x in opt.split("+") if x.strip()]
        elif isinstance(loss_opt, (list, tuple, set)):
            terms = [str(x).strip() for x in loss_opt]
        else:
            raise ValueError(f"Invalid loss_opt type: {type(loss_opt)}")
        terms_set = set(terms)
        invalid = terms_set - self._VALID_LOSS_TERMS
        if invalid:
            raise ValueError(f"Invalid loss_opt terms: {sorted(invalid)}; valid={sorted(self._VALID_LOSS_TERMS)}")
        return terms_set

    def _align_feature_dim(self, student_feature: torch.Tensor, teacher_feature: torch.Tensor) -> torch.Tensor:
        ds = student_feature.size(-1)
        dt = teacher_feature.size(-1)
        # print(f"Aligning feature dimension: student={ds}, teacher={dt}")
        if ds == dt:
            return student_feature
        if not self.allow_dim_truncation:
            raise ValueError(
                f"Feature dimension mismatch: student={ds}, teacher={dt}. "
                "Set allow_dim_truncation=True only for temporary backward compatibility."
            )
        if ds > dt:
            return student_feature[..., :dt]
        pad = torch.zeros(*student_feature.shape[:-1], dt - ds, device=student_feature.device, dtype=student_feature.dtype)
        return torch.cat([student_feature, pad], dim=-1)

    @staticmethod
    def _weighted_mean(elem: torch.Tensor, sample_weight: torch.Tensor = None):
        if sample_weight is None:
            return elem.mean()
        w = sample_weight.to(device=elem.device, dtype=elem.dtype)
        while w.dim() < elem.dim():
            w = w.unsqueeze(-1)
        denom = (torch.ones_like(elem) * w).sum().clamp_min(1e-8)
        return (elem * w).sum() / denom

    def _feature_distill(self, student_feature, teacher_feature, feature_mask=None, feature_sample_weight=None):
        s = self._align_feature_dim(student_feature, teacher_feature)
        t = teacher_feature.detach()

        s_norm = F.normalize(s, p=2, dim=-1)
        t_norm = F.normalize(t, p=2, dim=-1)
        cosine_elem = 1.0 - (s_norm * t_norm).sum(dim=-1)

        if self.feature_loss in ("mse", "cosine_mse"):
            if self.normalize_feature_for_mse:
                s_mse = F.layer_norm(s, s.shape[-1:])
                t_mse = F.layer_norm(t, t.shape[-1:])
            else:
                s_mse, t_mse = s, t
            mse_elem = ((s_mse - t_mse) ** 2).mean(dim=-1)

        mask = None
        if feature_mask is not None:
            mask = feature_mask.to(device=cosine_elem.device, dtype=cosine_elem.dtype)
            if mask.shape != cosine_elem.shape:
                if mask.numel() == cosine_elem.numel():
                    mask = mask.view_as(cosine_elem)
                else:
                    raise ValueError(f"feature_mask shape mismatch: expected {tuple(cosine_elem.shape)}, got {tuple(mask.shape)}")

        def masked_weighted_mean(elem):
            if mask is not None:
                elem = elem * mask
                denom_base = mask
                if feature_sample_weight is not None:
                    w = feature_sample_weight.to(device=elem.device, dtype=elem.dtype)
                    while w.dim() < elem.dim():
                        w = w.unsqueeze(-1)
                    denom = (denom_base * w).sum().clamp_min(1e-8)
                    return (elem * w).sum() / denom
                return elem.sum() / denom_base.sum().clamp_min(1e-8)
            return self._weighted_mean(elem, feature_sample_weight)

        if self.feature_loss == "cosine":
            return masked_weighted_mean(cosine_elem)
        if self.feature_loss == "mse":
            return masked_weighted_mean(mse_elem)
        if self.feature_loss == "cosine_mse":
            return 0.5 * masked_weighted_mean(cosine_elem) + 0.5 * masked_weighted_mean(mse_elem)
        return torch.zeros((), device=student_feature.device, dtype=student_feature.dtype)

    def forward(self, student_feature, student_logits, labels, teacher_feature, teacher_logits, kd_sample_weight=None,
                hard_sample_weight=None, feature_mask=None, feature_sample_weight=None, current_epoch=None,
                return_components: bool = False):
        labels = labels.float().to(student_logits.device)
        if labels.shape != student_logits.shape:
            if labels.numel() == student_logits.numel():
                labels = labels.view_as(student_logits)
            else:
                raise ValueError(f"labels shape mismatch: labels={tuple(labels.shape)} logits={tuple(student_logits.shape)}")

        zero = torch.zeros((), device=student_logits.device, dtype=student_logits.dtype)
        hard_loss = zero
        kd_loss = zero
        feat_loss = zero

        if "hard_loss" in self.enabled_losses:
            pos_weight = None
            if self.pos_weight is not None:
                pos_weight = torch.as_tensor(self.pos_weight, device=student_logits.device, dtype=student_logits.dtype)
            hard_elem = F.binary_cross_entropy_with_logits(student_logits, labels, pos_weight=pos_weight, reduction="none")
            hard_loss = self._weighted_mean(hard_elem, hard_sample_weight)

        kd_enabled = "logits_loss" in self.enabled_losses and self.alpha > 0
        if kd_enabled:
            if teacher_logits is None:
                raise ValueError("teacher_logits is required when logits_loss is enabled")
            t = self.temperature
            teacher_logits = teacher_logits.detach()
            if kd_sample_weight is None and self.use_uncertainty_weighting:
                kd_sample_weight = self.compute_uncertainty_weight(teacher_logits, current_epoch=current_epoch)
            if self.enable_label_aware_kd:
                p_t = torch.sigmoid(teacher_logits / t)
                p_rev = 1.0 - p_t
                teacher_pred = (teacher_logits >= 0).to(dtype=labels.dtype)
                correct_mask = (teacher_pred == labels).to(dtype=student_logits.dtype)
                wrong_mask = 1.0 - correct_mask
                conf = (p_t - 0.5).abs() * 2.0
                conf_w = conf.pow(self.reverse_suppression_gamma)
                loss_pos = F.binary_cross_entropy_with_logits(student_logits / t, p_t, reduction="none")
                loss_neg = F.binary_cross_entropy_with_logits(student_logits / t, p_rev, reduction="none")
                lambda_neg = self.reverse_suppression_weight
                if current_epoch is not None and self.reverse_suppression_warmup_epochs > 0:
                    if current_epoch <= self.reverse_suppression_warmup_epochs:
                        lambda_neg = 0.0
                kd_elem = (correct_mask * conf_w) * loss_pos + (lambda_neg * wrong_mask * conf_w) * loss_neg
            else:
                kd_elem = F.binary_cross_entropy_with_logits(student_logits / t, torch.sigmoid(teacher_logits / t), reduction="none")
            kd_loss = self._weighted_mean(kd_elem, kd_sample_weight) * (t ** 2)

        feat_enabled = "feature_loss" in self.enabled_losses and self.beta > 0 and self.feature_loss != "none"
        if feat_enabled:
            if student_feature is None or teacher_feature is None:
                raise ValueError("student_feature and teacher_feature are required when feature_loss is enabled")
            feat_loss = self._feature_distill(student_feature, teacher_feature.detach(), feature_mask, feature_sample_weight)

        total_loss = zero
        if "hard_loss" in self.enabled_losses:
            total_loss = total_loss + hard_loss
        if "logits_loss" in self.enabled_losses:
            total_loss = total_loss + self.alpha * kd_loss
        if "feature_loss" in self.enabled_losses:
            total_loss = total_loss + self.beta * feat_loss

        if not return_components:
            return total_loss
        weighted_hard = hard_loss if "hard_loss" in self.enabled_losses else zero
        weighted_kd = (self.alpha * kd_loss) if "logits_loss" in self.enabled_losses else zero
        weighted_feat = (self.beta * feat_loss) if "feature_loss" in self.enabled_losses else zero
        return {
            "loss": total_loss,
            "hard_loss": hard_loss.detach(),
            "kd_loss": kd_loss.detach(),
            "feat_loss": feat_loss.detach(),
            "weighted_hard_loss": weighted_hard.detach(),
            "weighted_kd_loss": weighted_kd.detach(),
            "weighted_feat_loss": weighted_feat.detach(),
            "alpha": torch.tensor(self.alpha, device=student_logits.device, dtype=student_logits.dtype),
            "beta": torch.tensor(self.beta, device=student_logits.device, dtype=student_logits.dtype),
            "temperature": torch.tensor(self.temperature, device=student_logits.device, dtype=student_logits.dtype),
        }

    def compute_uncertainty_weight(self, teacher_logits: torch.Tensor, current_epoch: int = None) -> torch.Tensor:
        if not self.use_uncertainty_weighting:
            return torch.ones_like(teacher_logits)
        if current_epoch is not None and current_epoch <= self.uncertainty_warmup_epochs:
            return torch.ones_like(teacher_logits)
        eps = 1e-8
        tlogits = teacher_logits.detach()
        p = torch.sigmoid(tlogits / self.uncertainty_temperature)
        entropy = -(p * torch.log(p + eps) + (1.0 - p) * torch.log(1.0 - p + eps))
        weight = 1.0 - entropy / math.log(2.0)
        return torch.clamp(weight, min=self.uncertainty_min_weight, max=1.0).to(dtype=teacher_logits.dtype, device=teacher_logits.device)
