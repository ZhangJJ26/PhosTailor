# SpermPhos: training and inference

从原仓库提取的核心训练和推理代码。此目录可以整体复制到新仓库，命令均在本目录执行。

仅附带一个模型 checkpoint：`checkpoints/student_best.pt`（SIGNOR 生殖领域学生模型，ESM-2 8M + LoRA + 序列融合分类器，约 43 MiB）。它与原仓库 `checkpoints/full_random/student_best.pt` 完全相同，不代表 Tumor/Cancer 模型。完整的原始训练配置和数据划分未随该 checkpoint 保存，因此这里的训练配置是可移植模板，不承诺逐位复现该权重或论文指标。

## 文件

- `gearnet/`：数据处理、模型、损失、训练循环、OPD 及训练进度记录。
- `script/downstream.py`：教师训练。
- `script/export_teacher_cache_com.py`：对学生训练集导出教师输出。
- `script/finetune_opd.py`：学生蒸馏训练（包括原有 OPD 闭环逻辑）。
- `script/predict_single.py`：单对预测及可选突变比较。
- `config/`：上述入口所需的相对路径配置。
- `compass-ptm/`：教师使用的 COMPASS 模型代码及两个必要查表张量；这两个 `.pt` 文件是辅助数据，不是额外模型 checkpoint。

没有包含网页、原始数据、结构库、实验结果、日志、教师模型权重或优化器状态。

## 安装和预测

建议使用 Python 3.12，安装 PyTorch 时选择适合本机的 CPU/CUDA 版本；依赖版本见 `requirements.txt`。

```bash
python -m pip install -r requirements.txt
python script/predict_single.py \
  --kinase-seq MGNAAAAKKGSEQESVKEFLAKAKEDFLKKWESPAQNTAHLDQF \
  --peptide VGRRQSISGPAPQAN \
  --device cpu
```

推理不需要结构、教师或训练数据。输入为激酶氨基酸序列和中心为 S/T/Y 的奇数长度磷酸化肽，推荐训练时使用的 15 aa；末端缺失可用 `_`。超过 1020 aa 的激酶按原学生实现保留前 1020 aa。输出包含 logit 和 sigmoid 分数；分数不等同于已校准的实验概率。

首次运行需要获取公开的 ESM-2 8M 配置、tokenizer 和基础权重。附带 checkpoint 包含学生参数，但原模型构造仍调用 `from_pretrained`。离线运行可指向已下载的 Hugging Face 模型目录：

```bash
python script/predict_single.py \
  --plm-source offline --plm-model-name /path/to/esm2_t6_8M_UR50D \
  --kinase-seq MGNAAAAKKGSEQESVKEFLAKAKEDFLKKWESPAQNTAHLDQF \
  --peptide VGRRQSISGPAPQAN --device cpu
```

也可以通过 `--device cuda:0` 使用 GPU。Python 接口：

```python
from script.predict_single import KinasePeptidePredictor

predictor = KinasePeptidePredictor(device="cpu")
print(predictor.predict("MGNAAAAKKGSEQESVKEFLAKAKEDFLKKWESPAQNTAHLDQF", "VGRRQSISGPAPQAN"))
```

## 训练资源和格式

训练数据及结构文件需自行准备，放入下面的位置或修改配置中的路径：

```text
data/teacher/{train,valid,test}.csv
data/student/{train,valid,test}.csv
data/structures/...
external/compass_best_model_stage1.pth
```

学生 CSV 至少需要 `kin_seq,11_mer,label,position`；`11_mer` 是历史列名，内容应是中心位点的 15 aa 肽。`label` 为 0/1，`position` 为原底物中的 1-based 位点。原数据加载器会过滤 `position > max_seq_len` 的样本。推荐额外提供全局唯一且稳定的 `row_id`，避免缓存 ID 随行顺序变化。若没有 `row_id`，缓存键还取决于 `kin_id,sub_id,position,label,sub_seq,11_mer,kin_seq` 和行号。

教师训练、缓存导出、OPD 闭环还需要 `sub_seq,sub_structure_path,kin_structure_path`（以及上述学生列），支持 PDB/mmCIF。结构文件建议平铺在 `data/structures/`，CSV 中只填文件名（如 `P12345.pdb`）；原路径解析器会丢弃该备用查找路径中的子目录。使用子目录时，请填写从发布目录出发实际存在的完整相对路径（如 `data/structures/subdir/P12345.pdb`）或绝对路径，并事先确认文件存在，避免原实现对缺失文件生成空结构图。缓存导出必须使用与学生训练相同的 CSV、行顺序、标识和过滤设置；教师训练结束自动导出的缓存只覆盖教师自己的训练集，不能直接用于不同的学生集。

COMPASS 教师需要独立获取其预训练权重，保存为 `external/compass_best_model_stage1.pth`。此权重未附带；还需可访问或预先缓存 `facebook/esm2_t33_650M_UR50D` 和 tokenizer 使用的 ESM-2 8M 资源。保留原仓库中的 COMPASS 代码与查表数据；公开发布前需由仓库作者确定本项目许可证并核实第三方代码、查表数据及预训练权重的再分发许可。本目录未擅自指定许可证。

## 训练步骤

配置默认 `cuda:0`，按本机修改；默认关闭 W&B，不需要账号。大模型教师训练需要足够显存。

```bash
# 1. 使用自己的教师数据训练，生成 outputs_teacher/teacher_best.pt
python script/downstream.py --config config/teacher.yaml

# 2. 在学生训练集上重新生成教师缓存
python script/export_teacher_cache_com.py --config config/cache.yaml \
  --checkpoint outputs_teacher/teacher_best.pt \
  --cache_split train --output outputs_teacher/teacher_cache.pt

# 3. 学生蒸馏和 OPD，生成 outputs_student/student_best.pt
python script/finetune_opd.py --config config/student.yaml

# 4. 用新权重推理
python script/predict_single.py --checkpoint outputs_student/student_best.pt \
  --kinase-seq MGNAAAAKKGSEQESVKEFLAKAKEDFLKKWESPAQNTAHLDQF \
  --peptide VGRRQSISGPAPQAN --device cpu
```

如已有匹配的教师缓存，仅做离线静态蒸馏，可在 `config/student.yaml` 中设 `use_opd_like: false`，此时不需要教师 checkpoint、COMPASS 权重或结构文件。配置中的 `teacher_cache` 仍需真实存在且与训练样本匹配。静态蒸馏与默认 OPD 训练是不同设置。

目录仅发布一个现成 checkpoint；上述训练命令会在运行时生成自己的教师和学生权重。没有附带数据和 COMPASS 预训练权重，因此不能直接执行完整科研训练复现。

## 发布

本地 checkpoint 是完整权重文件。若使用 Git LFS，先执行 `git lfs install` 再提交（已提供 `.gitattributes`）；也可将该文件作为 release 附件发布。校验和与实际检查记录见 `VERIFICATION.md`。
