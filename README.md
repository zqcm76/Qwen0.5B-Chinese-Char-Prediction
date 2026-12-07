# Qwen0.5B-Chinese-Char-Prediction

基于 `Qwen2.5-0.5B-Instruct` LoRA 微调的 **中文离散笔画序列 → 汉字识别与上下文纠错系统**，面向表面肌电（sEMG）手写笔画识别、空中书写交互及连续中文词句重构场景。

## 核心设计

1. **真实传感器噪声建模（33 类笔画混淆矩阵）**
   - 内置 33 类标准笔画标签（[assets/stroke_labels_33.json](assets/stroke_labels_33.json)）与行归一化 `33×33` 肌电分类混淆矩阵（[assets/emg_confusion_matrix_33x33.csv](assets/emg_confusion_matrix_33x33.csv)，平均单笔画准确率 `95.03%`）。
   - 仿真阶段在 33 类空间保留 `右点`（易混为 `捺/横`）与 `左点`（易混为 `撇/竖`）的物理误判差异，下游送入语言模型前规整为统一笔画名称体系（如 `左点/右点 → 点`）。

2. **覆盖 3,499 官方常用字的多领域数据管线**
   - 词表基于《现代汉语常用字表》（3,500 字）与规范笔顺库取交集，全部 **3,499** 个目标汉字在 `Qwen2.5` 分词器下均为 **单 token**。
   - 融合 **中文维基百科（40%）+ THUCNews 新闻（30%）+ LCCC 口语对话（20%）+ 唐诗与成语（10%）**，按文档/官方切分严格防泄露。
   - 训练集（80,000 条）采用**全词表分层保底采样（每字 ≥15 条）+ 自然频率混合 + 变长左侧上下文（含 25% 空上下文）**，并系统覆盖 5 类典型误差场景：
     - 完整干净笔顺识别
     - 33×33 真实肌电混淆噪声
     - 轻微书写/分割扰动（相邻笔顺颠倒、漏检删除、过分割插入）
     - 同音错别字语义纠错（如输入“代”的笔顺在“安全”上文下纠错为“带”）
     - 强先验前缀截断早期预测（仅输入前 50%～80% 笔画提前预测）

3. **轻量化高效微调与受限解码推理**
   - **训练**：冻结 `Qwen2.5-0.5B-Instruct` 底座，在全部线性层（`q/k/v/o/gate/up/down_proj`）挂载 `LoRA (r=32, alpha=64)`，严格仅对目标汉字 token 与 `<|im_end|>` 计算交叉熵损失；单张 6GB 显存 GPU（如 RTX 3060 `bf16` + SDPA）即可完成全量训练。
   - **单字推理**：采用 **3,499 常用字词表 Logit Masking**，单次前向传播即可直接输出 Top-K 汉字与概率，零幻觉且延迟低至毫秒级。
   - **连续整句解码**：支持自回归逐步将已识别汉字拼回左侧上下文，并提供 **贪心解码（Greedy）** 与 **字符级束搜索（Beam Search）** 缓解连续书写中的误差传播。

## 项目结构

```text
.
├── assets/
│   ├── stroke_labels_33.json            # 33 类 sEMG 笔画编号映射表
│   └── emg_confusion_matrix_33x33.csv   # 33x33 行归一化笔画混淆矩阵
├── data/
│   ├── common_chars_3500.txt            # 《现代汉语常用字表》（3,500 字）
│   └── char_pinyin.json                 # 离线汉字拼音表（用于同音字分组）
├── gf_stroke_cleaned_simple.json        # 汉字标准笔顺基础表
├── src/
│   ├── stroke_utils.py                  # 混淆矩阵加载、噪声仿真与统一 Prompt 构造
│   ├── download_data.py                 # 开源中文多领域语料下载与清洗脚本
│   ├── build_lexicon.py                 # 构建 3,499 单 token 常用字笔顺词典
│   ├── build_datasets.py                # 生成 80k 训练 / 5k 验证 / 5k 测试 / 300 连续句
│   ├── dict_baseline.py                 # 混淆矩阵加权编辑距离词典基线
│   ├── train_lora.py                    # Qwen2.5-0.5B-Instruct LoRA 微调脚本
│   ├── evaluate.py                      # 6 维度单字评测与典型案例对比
│   └── continuous_decode.py             # 连续整句自回归解码（Greedy vs Beam Search）
├── requirements.txt
└── README.md
```

## 环境准备

```bash
pip install -r requirements.txt
```

下载基础模型 `Qwen2.5-0.5B-Instruct` 放置于项目根目录 `./Qwen2.5-0.5B-Instruct/`（如需使用 LCCC 口语对话语料，将切分好的 `lccc_{train,valid,test}_nextchar.jsonl` 放置于 `./data/raw_lccc/`）。

## 使用流程

### 1. 下载多领域语料并构建词典与数据集

```bash
python src/download_data.py
python src/build_lexicon.py
python src/build_datasets.py
```

执行后将在 `data/` 下生成：
- `lexicon_3498.json`（3,499 常用字笔顺与单 token 映射词典）
- `train_80k.jsonl`（80,000 训练样本）
- `val_5k.jsonl` / `test_5k.jsonl`（各 5,000 条多领域无泄露评测样本）
- `val_zero_ctx_2k.jsonl`（2,000 条零上下文头/中/尾长尾字诊断集）
- `test_sentences_300.jsonl`（300 句多领域连续整句测试集）

### 2. 运行词典匹配基线（无上下文对比下界）

```bash
python src/dict_baseline.py
```

输出基于 33×33 混淆矩阵对数似然的加权 Damerau-Levenshtein 匹配结果至 `outputs/dict_baseline_metrics.json`。

### 3. LoRA 微调 `Qwen2.5-0.5B-Instruct`

```bash
# 快速冒烟测试（可选）
python src/train_lora.py --max_train_samples 2000 --epochs 1 --output_dir outputs/smoke_test

# 全量 80,000 样本训练（RTX 3060 6GB 峰值显存 ~3.5~4.3GB）
python src/train_lora.py \
  --epochs 5 \
  --batch_size 16 \
  --grad_accum 4 \
  --lr 4e-4 \
  --lora_r 32 \
  --lora_alpha 64 \
  --output_dir outputs/qwen05b_lora_stroke
```

每轮训练结束会自动在 `val_5k` 与 `val_zero_ctx_2k` 上执行词表受限快速评测，并保存最优 LoRA 适配器与 `training_history.json`。

### 4. 单字 6 维度评测与典型案例分析

```bash
python src/evaluate.py --adapter_dir outputs/qwen05b_lora_stroke
```

统计总体 Top-1/Top-3、分场景准确率、零上下文准确率、宏平均准确率及相对词典基线的净提升，并输出典型纠错案例对比至 `outputs/eval_report.json`。

### 5. 连续整句自回归解码

```bash
python src/continuous_decode.py \
  --adapter_dir outputs/qwen05b_lora_stroke \
  --beams 1 3 5
```

在 300 句连续测试集上对比 Greedy（`beam=1`）与 Beam Search（`beam=3, 5`）的字准确率（1 - CER）、整句完全匹配率、句首字准确率及单字解码延迟，结果保存至 `outputs/continuous_eval_report.json`。
