# From General Phosphorylation Knowledge to Efficient Discovery of Disease-Associated Kinase Signalling

**PhosTailor** — Training and inference code for structure-free, kinase–phosphosite prediction.

## Overview

PhosTailor transfers general phosphorylation knowledge from a multimodal teacher to a sequence-based student through response- and representation-level knowledge distillation and student-guided closed-loop teacher refinement. The teacher can use sequence, structural and biochemical information during training, whereas the deployed student predicts kinase–phosphosite compatibility from amino-acid sequences without retrieving protein structures or constructing graphs.

This repository contains the core training and inference components extracted from the original research codebase. It includes **one pretrained student checkpoint** for the reproductive-domain SIGNOR setting, along with scripts for teacher training, teacher-target caching, student distillation and single-pair inference.


## Repository contents

| Path | Description |
| --- | --- |
| `gearnet/` | Data processing, model definitions, losses, training loops, closed-loop refinement and progress tracking. |
| `script/downstream.py` | Multimodal teacher training. |
| `script/export_teacher_cache_com.py` | Export teacher logits and representations for student training samples. |
| `script/finetune_opd.py` | Student distillation training, including the original OPD-inspired closed-loop refinement. |
| `script/predict_single.py` | Single kinase–peptide prediction and optional mutation comparison. |
| `config/` | Relative-path configurations for the training and caching scripts. |
| `compass-ptm/` | COMPASS model source and two required lookup tensors used by the teacher. The lookup `.pt` files are auxiliary data, not pretrained model checkpoints. |
| `checkpoints/student_best.pt` | Released SIGNOR reproductive-domain student checkpoint. |
| `requirements.txt` | Python dependencies. |
| `VERIFICATION.md` | Checkpoint checksum and verification records. |

The only included model checkpoint is `checkpoints/student_best.pt` (approximately 43 MiB). It is identical to the original `checkpoints/full_random/student_best.pt` and uses **ESM-2 8M + LoRA + a sequence-fusion classifier**. It is **not** a Tumor or Cancer model checkpoint.

## Quick start: kinase–phosphosite prediction

### 1. Install dependencies

Python **3.12** is recommended. Install a PyTorch build appropriate for your CPU or CUDA environment, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the following commands from the repository root.

### 2. Run a prediction

```bash
python script/predict_single.py \
  --kinase-seq MGNAAAAKKGSEQESVKEFLAKAKEDFLKKWESPAQNTAHLDQF \
  --peptide VGRRQSISGPAPQAN \
  --device cpu
```

The predictor accepts a kinase amino-acid sequence and an **odd-length peptide centred on a serine (S), threonine (T) or tyrosine (Y)**. A **15-residue** window is recommended, matching the training input format. Use `_` to pad positions extending beyond protein termini. As in the original student implementation, kinase sequences longer than **1,020 residues** are truncated to their first 1,020 residues.

The output contains a prediction **logit** and its **sigmoid score**. Scores indicate model-estimated kinase–site compatibility and should **not** be interpreted as experimentally calibrated probabilities or proof of direct phosphorylation.

On first use, the model loader needs access to the public **ESM-2 8M** model configuration, tokenizer and base weights. Although the included checkpoint contains the trained student parameters, model construction still invokes `from_pretrained`.

For offline inference, point to a previously downloaded model directory:

```bash
python script/predict_single.py \
  --plm-source offline \
  --plm-model-name /path/to/esm2_t6_8M_UR50D \
  --kinase-seq MGNAAAAKKGSEQESVKEFLAKAKEDFLKKWESPAQNTAHLDQF \
  --peptide VGRRQSISGPAPQAN \
  --device cpu
```

To use a GPU, change `--device cpu` to `--device cuda:0`.

### Python API

```python
from script.predict_single import KinasePeptidePredictor

predictor = KinasePeptidePredictor(device="cpu")
result = predictor.predict(
    "MGNAAAAKKGSEQESVKEFLAKAKEDFLKKWESPAQNTAHLDQF",
    "VGRRQSISGPAPQAN",
)
print(result)
```

**Inference does not require** protein structures, a teacher checkpoint, teacher caches or any training data.

## Training

Training requires datasets and pretrained teacher dependencies that are **not distributed** in this repository. The following workflow is provided for users who wish to train models on their own data; it should not be treated as a reproduction of the released student weights.

### Required data and external weights

Prepare the following paths, or update the corresponding YAML configurations:

```text
data/
├── teacher/
│   ├── train.csv
│   ├── valid.csv
│   └── test.csv
├── student/
│   ├── train.csv
│   ├── valid.csv
│   └── test.csv
└── structures/
    └── ...
external/
└── compass_best_model_stage1.pth
```

Student CSV files must contain at least these columns:

| Column | Meaning |
| --- | --- |
| `kin_seq` | Kinase amino-acid sequence. |
| `11_mer` | Historical column name; store the **15-residue**, site-centred peptide here. |
| `label` | Binary training label (`0` or `1`). |
| `position` | **1-based** phosphosite position in the original substrate sequence. |

The original data loader filters out samples whose `position` exceeds `max_seq_len`. A stable, globally unique `row_id` is strongly recommended to keep teacher-cache keys consistent. Without `row_id`, the cache key also depends on `kin_id`, `sub_id`, `position`, `label`, `sub_seq`, `11_mer`, `kin_seq` and the CSV row index.

For **teacher training, teacher-cache export and closed-loop refinement**, also supply `sub_seq`, `sub_structure_path` and `kin_structure_path` along with the student columns. PDB and mmCIF structure formats are supported.

Structure filenames may be placed directly under `data/structures/` (for example, `P12345.pdb`). If structures are stored in subdirectories, use an existing full relative path from the repository root (for example, `data/structures/subdir/P12345.pdb`) or an absolute path. The fallback structure-file lookup uses basenames rather than preserving subdirectories. **Verify that all referenced structure files exist**: the original code may otherwise construct empty structure graphs.

The COMPASS-based teacher additionally requires the **separately obtained** pretrained weight file `external/compass_best_model_stage1.pth`, access to or a local copy of `facebook/esm2_t33_650M_UR50D`, and the ESM-2 8M resources used by the tokenizer. The COMPASS source and its two auxiliary lookup tensors are included, but the COMPASS pretrained checkpoint is not.

### Training workflow

The example configurations default to `cuda:0`; adjust them for your hardware. Weights & Biases logging is disabled by default.

**Step 1 — Train the multimodal teacher**

```bash
python script/downstream.py --config config/teacher.yaml
```

Expected output: `outputs_teacher/teacher_best.pt`.

**Step 2 — Generate teacher targets for the student training set**

```bash
python script/export_teacher_cache_com.py \
  --config config/cache.yaml \
  --checkpoint outputs_teacher/teacher_best.pt \
  --cache_split train \
  --output outputs_teacher/teacher_cache.pt
```

**Important:** Cache generation must use the **same student training CSV, row order, sample identifiers and filtering configuration** as student training. A cache exported automatically after teacher training covers the teacher's own training data and cannot be assumed to match a different student dataset.

**Step 3 — Train the student with distillation and closed-loop refinement**

```bash
python script/finetune_opd.py --config config/student.yaml
```

Expected output: `outputs_student/student_best.pt`.

**Step 4 — Use the newly trained checkpoint**

```bash
python script/predict_single.py \
  --checkpoint outputs_student/student_best.pt \
  --kinase-seq MGNAAAAKKGSEQESVKEFLAKAKEDFLKKWESPAQNTAHLDQF \
  --peptide VGRRQSISGPAPQAN \
  --device cpu
```

### Fixed-teacher offline distillation

To train a student using an existing, matching teacher cache **without** adaptive teacher updates, set the following in `config/student.yaml`:

```yaml
use_opd_like: false
```

This mode does not require a teacher checkpoint, COMPASS pretrained weights or structural files during student training, provided that a **valid teacher cache** already exists and is correctly matched to the student samples. It is a **different training configuration** from the default closed-loop refinement workflow.

## Reproducibility and release scope

This release provides the inference entry point, core training code, portable configuration templates and a single reproductive-domain student checkpoint. It does **not** include raw datasets, original data splits, structure databases, experimental results, logs, web-server code, teacher-model weights or optimizer states. In particular, no Tumor/Cancer checkpoint is provided.

Because the original training configuration and partitions were not retained with the released checkpoint, using the provided training commands on newly prepared datasets may produce different weights and evaluation results.

## Checkpoint distribution and third-party components

The student checkpoint is a complete local weight file. For GitHub distribution, initialize Git LFS before committing it (the repository includes `.gitattributes`):

```bash
git lfs install
```

Alternatively, distribute the weight file as a GitHub Release asset. See `VERIFICATION.md` for its checksum and verification details.

**Licensing:** No project license is asserted by this release. Before redistributing this repository or its model artifacts, the maintainers should establish the project's license and verify the terms applicable to bundled third-party source code, lookup tensors and pretrained weights.
