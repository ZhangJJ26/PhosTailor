import csv
import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import gemmi
import torch
from torch.utils.data import Dataset

_WARNED_BAD_STRUCTURES = set()


AA_TO_ID = {
    "A": 0, "C": 1, "D": 2, "E": 3, "F": 4, "G": 5, "H": 6, "I": 7, "K": 8, "L": 9,
    "M": 10, "N": 11, "P": 12, "Q": 13, "R": 14, "S": 15, "T": 16, "V": 17, "W": 18,
    "Y": 19, "X": 20,
}


@dataclass
class StructureGraph:
    node_feat: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    edge_feat: torch.Tensor
    edge_vec: torch.Tensor
    residue_letters: List[str]


class ESMTokenizer:
    """Lightweight tokenizer wrapper.

    Backend resolution order:
    1. HuggingFace `transformers.AutoTokenizer` from `model_name` (path or hub id).
       Use this to consume locally-downloaded ESM2 directories without touching
       the network. This is the preferred path.
    2. `fair-esm` package (legacy fallback). Only triggered when HF loading fails
       AND `model_name` looks like a fair-esm short name (e.g. `esm2_t6_8M_UR50D`).
       NOTE: this path will download weights from facebook public files on first use.
    3. Simple amino-acid index encoding.

    Token semantics:
    - "_" = padding / missing residue, not unknown amino acid
    - "X" = unknown amino acid
    """

    def __init__(self, model_name: str = "facebook/esm2_t6_8M_UR50D"):
        self.backend = "simple"
        self.tokenizer = None
        self.batch_converter = None
        self.alphabet = None
        self._unk_aa_id = None

        # Preferred: HuggingFace tokenizer from local path / hub id
        try:
            from transformers.models.esm.tokenization_esm import EsmTokenizer as AutoTokenizer  # pylint: disable=import-outside-toplevel

            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._unk_aa_id = self.tokenizer.convert_tokens_to_ids("X")
            self.backend = "hf"
            return
        except Exception:
            self.tokenizer = None

        # Legacy fallback: fair-esm short name (e.g. esm2_t6_8M_UR50D).
        # Only triggers when model_name has no "/" (HF-style ids would have one)
        # so that misconfigured paths fail loudly rather than silently going online.
        if "/" not in model_name and not os.path.isabs(model_name):
            try:
                import esm  # pylint: disable=import-outside-toplevel

                model, alphabet = getattr(esm.pretrained, model_name)()
                del model
                self.alphabet = alphabet
                self.batch_converter = alphabet.get_batch_converter()
                self.backend = "esm"
            except Exception:
                self.backend = "simple"

    def encode(self, sequence: str, max_length: int = 1022) -> torch.Tensor:
        sequence = str(sequence).upper()[:max_length]

        # HuggingFace backend: manual tokenization so "_" maps to PAD rather than
        # being passed through tokenizer.__call__ where it would error or become unk.
        if self.backend == "hf" and self.tokenizer is not None:
            cls_id = self.tokenizer.cls_token_id
            eos_id = self.tokenizer.eos_token_id
            pad_id = self.tokenizer.pad_token_id
            unk_id = self.tokenizer.unk_token_id

            token_ids = [cls_id]
            for aa in sequence:
                if aa == "_":
                    token_ids.append(pad_id)
                else:
                    tid = self.tokenizer.convert_tokens_to_ids(aa)
                    if tid is None or tid == unk_id:
                        tid = self._unk_aa_id if self._unk_aa_id is not None else unk_id
                    token_ids.append(tid)
            token_ids.append(eos_id)
            return torch.tensor(token_ids, dtype=torch.long)

        # fair-esm backend: manually tokenize so that "_" is treated as PAD.
        if self.backend == "esm" and self.alphabet is not None:
            token_ids = [self.alphabet.cls_idx]

            for aa in sequence:
                if aa == "_":
                    token_ids.append(self.alphabet.padding_idx)
                elif aa in AA_TO_ID:
                    token_ids.append(self.alphabet.get_idx(aa))
                else:
                    token_ids.append(self.alphabet.get_idx("X"))

            token_ids.append(self.alphabet.eos_idx)
            return torch.tensor(token_ids, dtype=torch.long)

        # Simple backend:
        # 0 is already used by your _pad_tokens() as padding.
        # Keep "_" as 0, not as X.
        ids = []
        for aa in sequence:
            if aa == "_":
                ids.append(0)  # PAD
            else:
                ids.append(AA_TO_ID.get(aa, AA_TO_ID["X"]) + 1)

        # mimic cls/eos tokens in a minimal way
        # keep 0 for special / padding to preserve compatibility
        return torch.tensor([0] + ids + [0], dtype=torch.long)
    

def _get_atom_by_name(residue, atom_name: str):
    atom_name = atom_name.strip().upper()
    for atom in residue:
        if atom.name.strip().upper() == atom_name:
            return atom
    return None


def _is_probably_amino_acid(residue) -> bool:
    """
    更稳妥的氨基酸判断：
    1) 优先走 gemmi 内置表；
    2) 对常见修饰氨基酸做 fallback；
    3) 最后用 backbone 原子启发式兜底。
    """
    resname = residue.name.strip().upper()

    # 1) 官方推荐路径：ResidueInfo.is_amino_acid()
    try:
        info = gemmi.find_tabulated_residue(resname)
        if info.is_amino_acid():
            return True
    except Exception:
        pass

    # 2) 常见修饰/非标准氨基酸兜底
    common_modified_aas = {
        "MSE",  # selenomethionine
        "SEP", "TPO", "PTR",  # phospho-Ser/Thr/Tyr
        "CSO", "CSD", "CME",
        "HYP", "MLY", "FME",
        "SEC", "PYL",
    }
    if resname in common_modified_aas:
        return True

    # 3) 启发式：有 CA，且至少像一个蛋白 backbone 片段
    atom_names = {atom.name.strip().upper() for atom in residue}
    if "CA" in atom_names and ("N" in atom_names or "C" in atom_names):
        return True

    return False


def _parse_structure_ca_coords(structure_file: str) -> Tuple[List[str], torch.Tensor]:
    """
    Parse CA coordinates from structure file (.pdb/.cif/.mmcif) via gemmi.

    约定：
    - 只读取 model 0
    - 按文件中的 chain / residue 顺序输出
    - 返回 residue 3-letter names 和对应 CA 坐标
    """
    empty = ([], torch.zeros((0, 3), dtype=torch.float32))

    if (not structure_file) or (not os.path.exists(structure_file)) or (not os.path.isfile(structure_file)):
        return empty

    try:
        st = gemmi.read_structure(structure_file)
    except Exception as e:
        # 同一路径只警告一次，避免训练日志被刷屏
        if structure_file not in _WARNED_BAD_STRUCTURES:
            print(f"[WARN] Failed to read structure {structure_file}: {e}")
            _WARNED_BAD_STRUCTURES.add(structure_file)
        return empty

    if len(st) == 0:
        return empty

    # 有些 PDB 场景下 setup_entities() 能帮助 Gemmi 更好理解聚合物实体；失败也不致命
    try:
        st.setup_entities()
    except Exception:
        pass

    model = st[0]
    residues: List[str] = []
    coords: List[List[float]] = []
    seen = set()

    water_names = {"HOH", "WAT", "DOD"}

    for chain in model:
        for res in chain:
            resname = res.name.strip().upper()

            # 跳过水
            if resname in water_names:
                continue

            # 跳过明显不是氨基酸的残基
            if not _is_probably_amino_acid(res):
                continue

            seqid = getattr(res, "seqid", None)
            if seqid is None:
                continue

            seq_num = getattr(seqid, "num", None)
            icode = str(getattr(seqid, "icode", "")).strip()

            # 没有序号时跳过
            if seq_num is None:
                continue

            # 用 chain + seq_num + insertion code 去重
            key = (str(chain.name), int(seq_num), icode)
            if key in seen:
                continue

            ca = _get_atom_by_name(res, "CA")
            if ca is None:
                continue

            seen.add(key)
            residues.append(resname)
            coords.append([float(ca.pos.x), float(ca.pos.y), float(ca.pos.z)])

    if not coords:
        return empty

    return residues, torch.tensor(coords, dtype=torch.float32)

_RES3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def _residue_node_feature(residue_3: str) -> List[float]:
    aa = _RES3_TO_1.get(residue_3, "X")
    feat = [0.0] * 21
    feat[AA_TO_ID.get(aa, 20)] = 1.0
    return feat


def _evenly_sample_indices(indices: Sequence[int], k: int) -> List[int]:
    if k <= 0 or not indices:
        return []
    if len(indices) <= k:
        return list(indices)
    if k == 1:
        return [indices[len(indices) // 2]]

    out = []
    n = len(indices)
    for i in range(k):
        pos = round(i * (n - 1) / (k - 1))
        out.append(indices[pos])
    return out


def _select_node_indices(n: int, center0: Optional[int], window_size: int, max_nodes: Optional[int]) -> List[int]:
    all_idx = list(range(n))
    if n == 0:
        return []
    if max_nodes is None or max_nodes <= 0 or n <= max_nodes:
        # print(f"[INFO] No node truncation applied (n={n}, max_nodes={max_nodes})")
        return all_idx

    if center0 is None:
        # print(f"[INFO] No center specified, applying simple head truncation to first {max_nodes} nodes.")
        # 原始策略：无中心位点时按序列顺序从头截断
        return all_idx[:max_nodes]

    half = max(0, window_size // 2)
    protect_start = max(0, center0 - half)
    protect_end = min(n, center0 + half + 1)
    protected = list(range(protect_start, protect_end))

    # 始终保留位点附近窗口，不做裁剪
    if len(protected) >= max_nodes:
        return protected

    protected_set = set(protected)
    remaining = [i for i in all_idx if i not in protected_set]
    extra = _evenly_sample_indices(remaining, max_nodes - len(protected))
    return sorted(protected + extra)


def build_structure_graph(
    structure_file: str,
    center_idx: Optional[int],
    window_size: int = 11,
    radius: float = 10.0,
    knn_k: int = 10,
    max_nodes: Optional[int] = 512,
) -> StructureGraph:
    def _empty_graph() -> StructureGraph:
        return StructureGraph(
            node_feat=torch.zeros((1, 21), dtype=torch.float32),
            edge_index=torch.zeros((2, 1), dtype=torch.long),
            edge_type=torch.zeros((1,), dtype=torch.long),
            edge_feat=torch.zeros((1, 14), dtype=torch.float32),
            edge_vec=torch.zeros((1, 3), dtype=torch.float32),
            residue_letters=["X"],
        )

    residues, coords = _parse_structure_ca_coords(structure_file)
    if coords.numel() == 0:
        return _empty_graph()

    center0 = None
    if center_idx is not None and center_idx > 0 and len(residues) > 0:
        center0 = max(0, min(center_idx - 1, len(residues) - 1))

    selected = _select_node_indices(
        n=len(residues),
        center0=center0,
        window_size=window_size,
        max_nodes=max_nodes,
    )
    if not selected:
        return _empty_graph()

    residues = [residues[i] for i in selected]
    coords = coords[selected]

    n = coords.shape[0]
    node_feat = torch.tensor([_residue_node_feature(r) for r in residues], dtype=torch.float32)
    dist = torch.cdist(coords, coords)

    edges: List[List[int]] = []
    etypes: List[int] = []

    # relation 0: residue sequential edges
    for i in range(n - 1):
        edges.extend([[i, i + 1], [i + 1, i]])
        etypes.extend([0, 0])

    # relation 1: radius edges
    for i in range(n):
        for j in range(n):
            if i != j and dist[i, j] <= radius:
                edges.append([i, j])
                etypes.append(1)

    # relation 2: knn edges
    if n > 1:
        values, idx = torch.topk(dist, k=min(knn_k + 1, n), largest=False)
        del values
        for i in range(n):
            for j in idx[i].tolist():
                if i != j:
                    edges.append([i, j])
                    etypes.append(2)

    if not edges:
        edges = [[0, 0]]
        etypes = [0]

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(etypes, dtype=torch.long)

    src = edge_index[0]
    dst = edge_index[1]
    rel_vec = coords[dst] - coords[src]
    rel_dist = rel_vec.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    unit_vec = rel_vec / rel_dist

    # distance bucket one-hot (0~4,4~8,8~12,12~16,16~20,>=20)
    dist_bins = torch.tensor([4.0, 8.0, 12.0, 16.0, 20.0], dtype=torch.float32)
    dist_bucket = torch.bucketize(rel_dist.squeeze(-1), dist_bins)
    dist_bucket_oh = torch.zeros((dist_bucket.size(0), 6), dtype=torch.float32)
    dist_bucket_oh.scatter_(1, dist_bucket.unsqueeze(1), 1.0)

    # local tangent from CA trace for angle feature
    tangent = torch.zeros_like(coords)
    if n > 1:
        tangent[0] = coords[1] - coords[0]
        tangent[-1] = coords[-1] - coords[-2]
    if n > 2:
        tangent[1:-1] = coords[2:] - coords[:-2]
    tangent = tangent / tangent.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    cos_src = (tangent[src] * unit_vec).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    cos_dst = (tangent[dst] * (-unit_vec)).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)

    # edge type one-hot to preserve relation semantics
    etype_oh = torch.zeros((edge_type.size(0), 3), dtype=torch.float32)
    etype_oh.scatter_(1, edge_type.unsqueeze(1), 1.0)

    edge_feat = torch.cat([dist_bucket_oh, unit_vec, cos_src, cos_dst, etype_oh], dim=-1)
    return StructureGraph(
        node_feat=node_feat,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_feat=edge_feat,
        edge_vec=unit_vec,
        residue_letters=[_RES3_TO_1.get(r, "X") for r in residues],
    )


class _BasePhosDataset(Dataset):
    def __init__(
        self,
        csv_file: str,
        protein_dir: str,
        max_seq_len: int = 1022,
        kinase_max_seq_len: int = 1020,
        kinase_truncation_strategy: str = "head",
        kinase_functional_window: int = 96,
        window_size: int = 11,
        max_struct_nodes: int = 512,
        enable_graph_cache: bool = True,
        plm_model_name: str = "facebook/esm2_t6_8M_UR50D",
    ):
        self.records = []
        self.protein_dir = protein_dir
        self.max_seq_len = max_seq_len
        self.kinase_max_seq_len = min(max_seq_len, kinase_max_seq_len)
        self.kinase_truncation_strategy = kinase_truncation_strategy
        self.kinase_functional_window = kinase_functional_window
        self.window_size = window_size
        self.max_struct_nodes = max_struct_nodes
        self.enable_graph_cache = enable_graph_cache
        self.tokenizer = ESMTokenizer(model_name=plm_model_name)
        self._structure_seq_cache: Dict[str, str] = {}
        with open(csv_file, "r", encoding="utf-8") as fin:
            reader = csv.DictReader(fin)
            for row in reader:
                # 若底物位点超出截断后的可见范围，则剔除该样本
                try:
                    pos = int(float(row.get("position", 0)))
                except Exception:
                    pos = 0
                if pos > self.max_seq_len:
                    continue
                self.records.append(row)

    @staticmethod
    def _build_sample_id(row: Dict, idx: int) -> str:
        """Build a stable sample id with low collision risk across splits/modes."""
        row_id = str(row.get("row_id", "")).strip()
        if row_id:
            return f"row:{row_id}"

        kin_id = str(row.get("kin_id", "")).strip()
        sub_id = str(row.get("sub_id", "")).strip()
        position = str(row.get("position", "")).strip()
        label = str(row.get("label", "")).strip()
        seq_fingerprint_raw = "|".join(
            [
                str(row.get("sub_seq", "")).strip(),
                str(row.get("11_mer", "")).strip(),
                str(row.get("kin_seq", "")).strip(),
            ]
        )
        seq_hash = hashlib.sha1(seq_fingerprint_raw.encode("utf-8")).hexdigest()[:12]
        return f"cmp:{kin_id}|{sub_id}|{position}|{label}|h:{seq_hash}|i:{idx}"

    def __len__(self) -> int:
        return len(self.records)

    def _full_path(self, maybe_name: str) -> str:
        if not maybe_name or not str(maybe_name).strip():
            return ""

        if os.path.exists(maybe_name):
            if os.path.isfile(maybe_name):
                return maybe_name
            return ""

        if os.path.isabs(maybe_name):
            return maybe_name

        base = os.path.join(self.protein_dir, os.path.basename(maybe_name))
        if os.path.exists(base) and os.path.isfile(base):
            return base

        root, ext = os.path.splitext(base)
        if ext:
            return base

        for candidate_ext in [".cif", ".mmcif", ".pdb"]:
            p = root + candidate_ext
            if os.path.exists(p) and os.path.isfile(p):
                return p
        return base

    def _kinase_functional_centers(self, sequence: str) -> List[int]:
        seq = sequence.upper()
        centers = []
        # 常见激酶保守模体（粗粒度启发式）
        motifs = [
            r"G..G..G",  # gly-rich loop
            r"[VILM]AIK",  # beta3 Lys motif neighborhood
            r"HRD",  # catalytic loop
            r"DFG",  # activation segment start
            r"APE",  # activation segment tail
        ]
        for pat in motifs:
            m = re.search(pat, seq)
            if m:
                centers.append((m.start() + m.end()) // 2)
        # 去重并排序
        return sorted(set(centers))

    @staticmethod
    def _crop_contiguous(sequence: str, start: int, end: int, max_len: int) -> str:
        """Contiguous crop with symmetric context expansion."""
        n = len(sequence)
        start = max(0, min(start, n))
        end = max(start, min(end, n))
        span = end - start

        if n <= max_len:
            return sequence
        if span >= max_len:
            center = (start + end) // 2
            left = max(0, center - max_len // 2)
            right = left + max_len
            if right > n:
                right = n
                left = n - max_len
            return sequence[left:right]

        need = max_len - span
        left_extra = need // 2
        right_extra = need - left_extra
        left = max(0, start - left_extra)
        right = min(n, end + right_extra)
        # 边界补齐
        cur = right - left
        if cur < max_len:
            short = max_len - cur
            shift_left = min(left, short)
            left -= shift_left
            short -= shift_left
            right = min(n, right + short)
        return sequence[left:right]

    @staticmethod
    def _truncate_substrate_around_position(sequence: str, position_1based: int, max_len: int) -> Tuple[str, int]:
        """
        Keep substrate sequence unchanged if short enough.
        If too long, crop a contiguous window centered at catalytic site position.

        Returns:
            cropped sequence, updated 1-based position in the cropped sequence
        """
        n = len(sequence)
        if n <= max_len:
            safe_pos = max(1, min(position_1based if position_1based > 0 else 1, max(1, n)))
            return sequence, safe_pos

        center0 = max(0, min((position_1based - 1) if position_1based > 0 else 0, n - 1))
        left = center0 - max_len // 2
        right = left + max_len
        if left < 0:
            left = 0
            right = max_len
        if right > n:
            right = n
            left = n - max_len

        cropped = sequence[left:right]
        new_pos = center0 - left + 1
        new_pos = max(1, min(new_pos, len(cropped)))
        return cropped, new_pos

    def _predict_kinase_domain_span(self, sequence: str) -> Optional[Tuple[int, int]]:
        """Heuristic kinase-domain span prediction from conserved motifs."""
        seq = sequence.upper()

        gly = re.search(r"G..G..G", seq)
        hrd = re.search(r"HRD", seq)
        dfg = re.search(r"DFG", seq)
        ape = re.search(r"APE", seq)

        # 优先使用 N-lobe gly-loop 到 activation segment 末端的组合
        if gly and ape:
            start = max(0, gly.start() - 35)
            end = min(len(seq), ape.end() + 55)
            if end - start >= 120:
                return start, end

        if gly and dfg:
            start = max(0, gly.start() - 35)
            end = min(len(seq), dfg.end() + 130)
            if end - start >= 120:
                return start, end

        if gly and hrd:
            start = max(0, gly.start() - 35)
            end = min(len(seq), hrd.end() + 120)
            if end - start >= 120:
                return start, end

        return None

    def _truncate_kinase_sequence(self, sequence: str) -> str:
        max_len = self.kinase_max_seq_len
        if len(sequence) <= max_len:
            return sequence
        # 长序列默认按保守结构域优先裁剪，避免简单头截断破坏功能区对应关系
        # 1) 优先保留预测的激酶结构域区段（连续片段）
        domain_span = self._predict_kinase_domain_span(sequence)
        if domain_span is not None:
            return self._crop_contiguous(sequence, domain_span[0], domain_span[1], max_len)

        # 2) 退化到模体聚簇区域（仍保持连续）
        centers = self._kinase_functional_centers(sequence)
        if centers:
            half = max(16, int(self.kinase_functional_window) // 2)
            start = max(0, min(centers) - half)
            end = min(len(sequence), max(centers) + half + 1)
            return self._crop_contiguous(sequence, start, end, max_len)

        # 3) 再退化为中间截取
        n = len(sequence)
        start = max(0, (n - max_len) // 2)
        return sequence[start : start + max_len]

    @staticmethod
    def _res3_list_to_seq(residues: List[str]) -> str:
        return "".join(_RES3_TO_1.get(r, "X") for r in residues)

    def _structure_seq(self, structure_file: Optional[str]) -> str:
        if not structure_file:
            return ""
        if structure_file in self._structure_seq_cache:
            return self._structure_seq_cache[structure_file]
        residues, _ = _parse_structure_ca_coords(structure_file)
        seq = self._res3_list_to_seq(residues)
        self._structure_seq_cache[structure_file] = seq
        return seq

    def _predict_kinase_conserved_center(self, sequence: str) -> Optional[int]:
        """Return 1-based center index of predicted conserved/functional region."""
        if not sequence:
            return None
        span = self._predict_kinase_domain_span(sequence)
        if span is not None:
            return int((span[0] + span[1]) // 2) + 1
        centers = self._kinase_functional_centers(sequence)
        if centers:
            return int(centers[len(centers) // 2]) + 1
        return max(1, len(sequence) // 2)

    def _resolve_kinase_seq_with_structure(self, row_seq: str, structure_file: Optional[str]) -> str:
        del structure_file
        # 原始策略：激酶序列始终使用数据集原始序列，不由结构反推
        return row_seq


class TeacherPhosDataset(_BasePhosDataset):
    def __init__(
        self,
        csv_file: str,
        protein_dir: str,
        max_seq_len: int = 1022,
        kinase_max_seq_len: int = 1020,
        kinase_truncation_strategy: str = "head",
        kinase_functional_window: int = 96,
        window_size: int = 11,
        max_struct_nodes: int = 512,
        enable_graph_cache: bool = True,
        graph_cache_dir: Optional[str] = None,
        precompute_graphs: bool = False,
        force_rebuild_graph_cache: bool = False,
        plm_model_name: str = "facebook/esm2_t6_8M_UR50D",
    ):
        super().__init__(
            csv_file=csv_file,
            protein_dir=protein_dir,
            max_seq_len=max_seq_len,
            kinase_max_seq_len=kinase_max_seq_len,
            kinase_truncation_strategy=kinase_truncation_strategy,
            kinase_functional_window=kinase_functional_window,
            window_size=window_size,
            max_struct_nodes=max_struct_nodes,
            enable_graph_cache=enable_graph_cache,
            plm_model_name=plm_model_name,
        )
        self.graph_cache_dir = graph_cache_dir
        if self.graph_cache_dir:
            os.makedirs(self.graph_cache_dir, exist_ok=True)
        self._graph_cache: Dict[Tuple, StructureGraph] = {}
        self.force_rebuild_graph_cache = force_rebuild_graph_cache

        if precompute_graphs:
            for row in self.records:
                sub_pdb = self._full_path(row["sub_structure_path"])
                kin_pdb = self._full_path(row["kin_structure_path"])
                self._get_graph(sub_pdb, center_idx=None)
                self._get_graph(kin_pdb, center_idx=None)

    def _build_cache_key(self, structure_file: str, center_idx: Optional[int], window_size: int) -> Tuple:
        abs_path = os.path.abspath(structure_file)
        try:
            stat = os.stat(abs_path)
            mtime_ns = int(stat.st_mtime_ns)
            file_size = int(stat.st_size)
        except OSError:
            mtime_ns = -1
            file_size = -1
        feature_schema_version = "edge14_v3"
        return (abs_path, center_idx, window_size, self.max_struct_nodes, mtime_ns, file_size, feature_schema_version)

    def _disk_cache_path(self, cache_key: Tuple) -> str:
        raw = json.dumps(cache_key, ensure_ascii=False, sort_keys=False)
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()
        return os.path.join(self.graph_cache_dir, f"{digest}.pt")

    @staticmethod
    def _is_valid_graph_obj(obj) -> bool:
        required = ("node_feat", "edge_index", "edge_type", "edge_feat", "edge_vec")
        if not all(hasattr(obj, attr) for attr in required):
            return False
        if not hasattr(obj, "residue_letters"):
            return False
        if not isinstance(obj.residue_letters, list):
            return False
        if len(obj.residue_letters) != obj.node_feat.size(0):
            return False
        if not torch.is_tensor(obj.edge_feat) or obj.edge_feat.dim() != 2:
            return False
        if obj.edge_feat.size(-1) != 14:
            # stale cache from old feature schema (e.g. edge dim=15)
            return False
        if not torch.is_tensor(obj.edge_vec) or obj.edge_vec.dim() != 2 or obj.edge_vec.size(-1) != 3:
            return False
        return True

    def _load_graph_from_disk(self, cache_key: Tuple) -> Optional[StructureGraph]:
        if not self.graph_cache_dir:
            return None
        cache_path = self._disk_cache_path(cache_key)
        if not os.path.exists(cache_path):
            return None

        try:
            try:
                graph = torch.load(cache_path, map_location="cpu", weights_only=False)
            except TypeError:
                graph = torch.load(cache_path, map_location="cpu")
        except Exception:
            return None

        if not self._is_valid_graph_obj(graph):
            return None
        return graph

    def _save_graph_to_disk(self, cache_key: Tuple, graph: StructureGraph) -> None:
        if not self.graph_cache_dir:
            return
        cache_path = self._disk_cache_path(cache_key)
        # Multiple inference workers may build the same graph concurrently.
        # A process-specific temporary path prevents workers from corrupting or
        # deleting each other's in-progress file; os.replace remains atomic.
        tmp_path = cache_path + f".{os.getpid()}.tmp"
        try:
            torch.save(graph, tmp_path)
            os.replace(tmp_path, cache_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def _get_graph(self, structure_file: str, center_idx: Optional[int], window_size_override: Optional[int] = None) -> StructureGraph:
        window_size = int(window_size_override) if window_size_override is not None else self.window_size
        cache_key = self._build_cache_key(structure_file, center_idx, window_size)
        if self.enable_graph_cache and (not self.force_rebuild_graph_cache) and cache_key in self._graph_cache:
            return self._graph_cache[cache_key]

        if not self.force_rebuild_graph_cache:
            disk_graph = self._load_graph_from_disk(cache_key)
            if disk_graph is not None:
                if self.enable_graph_cache:
                    self._graph_cache[cache_key] = disk_graph
                return disk_graph

        graph = build_structure_graph(
            structure_file,
            center_idx=center_idx,
            window_size=window_size,
            max_nodes=self.max_struct_nodes,
        )
        self._save_graph_to_disk(cache_key, graph)
        if self.enable_graph_cache:
            self._graph_cache[cache_key] = graph
        return graph

    def __getitem__(self, idx: int) -> Dict:
        row = self.records[idx]
        label = float(row["label"])
        pos_raw = int(float(row.get("position", 0)))
        # print(f"Processing sample {idx}: label={label}, position={pos_raw}")
        sub_pdb = self._full_path(row["sub_structure_path"])
        kin_pdb = self._full_path(row["kin_structure_path"])
        # 底物序列严格使用数据集原始序列，不根据结构反推
        substrate_seq = row["sub_seq"][:self.max_seq_len]
        pos = pos_raw
        kinase_seq = row["kin_seq"][:self.kinase_max_seq_len]
        
        # print(f"Loading substrate structure from: {sub_pdb}")
        # print(f"Loading kinase structure from: {kin_pdb}")

        substrate_graph = self._get_graph(sub_pdb, center_idx=None)
        kinase_graph = self._get_graph(kin_pdb, center_idx=None)
        # print(f"Loaded substrate graph with {substrate_graph.node_feat.size(0)} nodes and kinase graph with {kinase_graph.node_feat.size(0)} nodes.")
        sample_id = self._build_sample_id(row, idx)

        return {
            "id": sample_id,
            "sample_id": sample_id,
            "label": torch.tensor([label], dtype=torch.float32),
            "position": torch.tensor(pos, dtype=torch.long),
            "substrate_sequence": substrate_seq,
            "kinase_sequence": kinase_seq,
            "substrate_tokens": self.tokenizer.encode(substrate_seq, self.max_seq_len),
            "kinase_tokens": self.tokenizer.encode(kinase_seq, self.kinase_max_seq_len),
            "substrate_graph": substrate_graph,
            "kinase_graph": kinase_graph,
        }


class StudentPhosDataset(_BasePhosDataset):
    def __getitem__(self, idx: int) -> Dict:
        row = self.records[idx]
        label = float(row["label"])
        pos_raw = int(float(row.get("position", 0)))
        # 底物序列严格使用数据集原始序列，不根据结构反推
        substrate_seq = row["11_mer"][:self.max_seq_len]
        pos = pos_raw
        # Student 保持轻量：仅基于序列做激酶保守区域提取/截断，不依赖结构
        kinase_seq = row["kin_seq"][:self.kinase_max_seq_len]
        sample_id = self._build_sample_id(row, idx)
        return {
            "id": sample_id,
            "sample_id": sample_id,
            "label": torch.tensor([label], dtype=torch.float32),
            "position": torch.tensor(pos, dtype=torch.long),
            "substrate_tokens": self.tokenizer.encode(substrate_seq, self.max_seq_len),
            "kinase_tokens": self.tokenizer.encode(kinase_seq, self.kinase_max_seq_len),
        }


class DualViewPhosDataset(TeacherPhosDataset):
    """Dual-view dataset: teacher-view + student-view from the same sample."""

    def __getitem__(self, idx: int) -> Dict:
        row = self.records[idx]
        label = float(row["label"])
        pos_raw = int(float(row.get("position", 0)))
        sample_id = self._build_sample_id(row, idx)

        teacher_sub_seq = row["sub_seq"][:self.max_seq_len]
        teacher_kin_seq = row["kin_seq"][:self.kinase_max_seq_len]
        student_sub_seq = row["11_mer"][:self.max_seq_len]
        student_kin_seq = row["kin_seq"][:self.kinase_max_seq_len]

        sub_pdb = self._full_path(row.get("sub_structure_path", ""))
        kin_pdb = self._full_path(row.get("kin_structure_path", ""))
        substrate_graph = self._get_graph(sub_pdb, center_idx=None)
        kinase_graph = self._get_graph(kin_pdb, center_idx=None)

        return {
            "sample_id": sample_id,
            "id": sample_id,
            "label": torch.tensor([label], dtype=torch.float32),
            "teacher_inputs": {
                "sample_id": sample_id,
                "position": torch.tensor(pos_raw, dtype=torch.long),
                "substrate_sequence": teacher_sub_seq,
                "kinase_sequence": teacher_kin_seq,
                "substrate_tokens": self.tokenizer.encode(teacher_sub_seq, self.max_seq_len),
                "kinase_tokens": self.tokenizer.encode(teacher_kin_seq, self.kinase_max_seq_len),
                "substrate_graph": substrate_graph,
                "kinase_graph": kinase_graph,
            },
            "student_inputs": {
                "sample_id": sample_id,
                "position": torch.tensor(pos_raw, dtype=torch.long),
                "substrate_tokens": self.tokenizer.encode(student_sub_seq, self.max_seq_len),
                "kinase_tokens": self.tokenizer.encode(student_kin_seq, self.kinase_max_seq_len),
            },
        }


def _pad_tokens(token_list: List[torch.Tensor]) -> torch.Tensor:
    max_len = max(x.size(0) for x in token_list)
    out = torch.zeros((len(token_list), max_len), dtype=torch.long)
    for i, tok in enumerate(token_list):
        out[i, : tok.size(0)] = tok
    return out


def collate_teacher(batch: List[Dict]) -> Dict:
    return {
        "sample_id": [x.get("sample_id", x["id"]) for x in batch],
        "id": [x["id"] for x in batch],
        "label": torch.stack([x["label"] for x in batch], dim=0),
        "position": torch.stack([x["position"] for x in batch], dim=0),
        "substrate_sequence": [x["substrate_sequence"] for x in batch],
        "kinase_sequence": [x["kinase_sequence"] for x in batch],
        "substrate_tokens": _pad_tokens([x["substrate_tokens"] for x in batch]),
        "kinase_tokens": _pad_tokens([x["kinase_tokens"] for x in batch]),
        "substrate_graph": [x["substrate_graph"] for x in batch],
        "kinase_graph": [x["kinase_graph"] for x in batch],
    }


def collate_student(batch: List[Dict]) -> Dict:
    return {
        "sample_id": [x.get("sample_id", x["id"]) for x in batch],
        "id": [x["id"] for x in batch],
        "label": torch.stack([x["label"] for x in batch], dim=0),
        "position": torch.stack([x["position"] for x in batch], dim=0),
        "substrate_tokens": _pad_tokens([x["substrate_tokens"] for x in batch]),
        "kinase_tokens": _pad_tokens([x["kinase_tokens"] for x in batch]),
    }


def collate_dual_view(batch: List[Dict]) -> Dict:
    sample_ids = [x["sample_id"] for x in batch]
    return {
        "sample_id": sample_ids,
        "id": sample_ids,
        "label": torch.stack([x["label"] for x in batch], dim=0),
        "alignment_ok": all(
            x["sample_id"] == x["teacher_inputs"]["sample_id"] == x["student_inputs"]["sample_id"]
            for x in batch
        ),
        "teacher_inputs": {
            "sample_id": sample_ids,
            "position": torch.stack([x["teacher_inputs"]["position"] for x in batch], dim=0),
            "substrate_sequence": [x["teacher_inputs"]["substrate_sequence"] for x in batch],
            "kinase_sequence": [x["teacher_inputs"]["kinase_sequence"] for x in batch],
            "substrate_tokens": _pad_tokens([x["teacher_inputs"]["substrate_tokens"] for x in batch]),
            "kinase_tokens": _pad_tokens([x["teacher_inputs"]["kinase_tokens"] for x in batch]),
            "substrate_graph": [x["teacher_inputs"]["substrate_graph"] for x in batch],
            "kinase_graph": [x["teacher_inputs"]["kinase_graph"] for x in batch],
        },
        "student_inputs": {
            "sample_id": sample_ids,
            "position": torch.stack([x["student_inputs"]["position"] for x in batch], dim=0),
            "substrate_tokens": _pad_tokens([x["student_inputs"]["substrate_tokens"] for x in batch]),
            "kinase_tokens": _pad_tokens([x["student_inputs"]["kinase_tokens"] for x in batch]),
        },
    }
