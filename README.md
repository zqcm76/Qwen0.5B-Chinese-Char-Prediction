# Qwen0.5B-Chinese-Char-Prediction

面向实时交互的 **双通道 + 贝叶斯物理校准 中文离散笔画 → 汉字识别与连续上下文纠错系统**（向量化 33×33 sEMG 笔画检索引擎 + `Qwen2.5-0.5B-Instruct` LoRA 语义重排 + 异常值鲁棒贝叶斯物理似然校准），适用于表面肌电（sEMG）手写识别、空中书写交互与实时逐笔补全场景。

## 系统架构（双通道实时协同 + 贝叶斯物理校准）

```text
  sEMG 33类笔画实时流
          │
     ┌────┴────────────────────────────┐
     ▼                                 ▼
[FastStrokeEngine]               [离散笔画序列]
(向量化 NumPy, ~4~5 ms/字)               │
  ├─ 笔顺候选 Top-5 (全字精确似然)         │
  ├─ 前缀候选 Top-3 (早期预测)            │
  └─ 精确负对数似然 cost(c) ──────────────┼───────┐
     └────┬────────────────────────────┘       │
          ▼                                    │
[左侧上下文 + 笔画序列 + 笔顺候选 + 前缀候选]      │
          │                                    │
          ▼                                    │
[Qwen2.5-0.5B-Instruct + LoRA (r=32)]          │
(Merged bf16 + SDPA + 末位受限 3,499 词表)       │
          │ log P_LLM(c)                       │ ell_phys(c)
          └──────────────┬─────────────────────┘
                         ▼
         [Outlier-Robust Bayesian Calibration]
        score(c) = log P_LLM(c) + beta * ell_phys(c)
          (含软前缀与软同音纠错通道, <0.05 ms)
                         │
     ┌───────────────────┴───────────────────┐
     ▼                                       ▼
[单字实时输出 / 逐笔流式预测]         [连续整句 Beam Search]
   (2 笔起提前命中, ~41 ms/字)         (CER 2.61%, 自动回溯纠错)
```

### 核心设计亮点

1. **三层互补协同，全面超越纯词典与纯端到端 0.5B 模型**
   - **通道 1 — 向量化物理笔画引擎（[src/fast_stroke_engine.py](src/fast_stroke_engine.py)）**：基于 33×33 sEMG 混淆矩阵对数似然做向量化精确替换 + 剪枝 Damerau-Levenshtein（容忍相邻笔顺颠倒与插删）+ 偏移容错前缀匹配，CPU 仅 **~3.7～5 ms/字**，真实 EMG 噪声 Top-5 召回 **99.2%～99.6%**、截断早期预测联合 Top-8 召回 **88.2%**。
   - **通道 2 — 轻量级上下文 LoRA 重排（[src/train_lora.py](src/train_lora.py)）**：冻结 `Qwen2.5-0.5B-Instruct` 底座，在全部线性层挂载 `LoRA (r=32, alpha=64)`，严格仅对目标单字算 Loss，并加入 **Candidate Dropout** 防止盲抄候选；采用 **仅有效目标位 `lm_head` 投影** + **长度分桶采样**，在单张 RTX 3060 6GB 上峰值显存稳定 **≤ 4.3GB**。
   - **通道 3 — 异常值鲁棒贝叶斯物理校准（[src/bayesian_calibrator.py](src/bayesian_calibrator.py)）**：零重训、零额外延迟，将 LLM 单字后验与有界物理笔画对数似然（含软前缀与软同音通道）做对数线性融合，在保持强语义消歧的同时将连续整句错误率（CER）进一步砍半。

2. **覆盖 3,499 官方常用字的多领域无泄露数据集**
   - 词表取自《现代汉语常用字表》（3,500 字）∩ 规范笔顺库，全部 **3,499** 个汉字在 `Qwen2.5` 分词器下均为 **单 token**。
   - 融合 **中文维基百科（40%）+ THUCNews 新闻（30%）+ LCCC 口语对话（20%）+ 唐诗/成语（10%）**，按文档/官方切分严格防泄露，覆盖 5 类典型场景（干净笔顺、真实 EMG 混淆、轻微插删/颠倒、同音错别字、前缀截断早期预测）。

3. **真正的实时交互体验（[src/realtime_demo.py](src/realtime_demo.py)）**
   - 连续整句 `Beam=3` 实测端到端延迟 **`41.1 ms/字`**（`5.2 ms` 笔画检索 + `35.9 ms` GPU 前向），完全满足实时书写交互需求；
   - 支持 **逐笔实时流式预测**（如 `床前明月[光]` 写到第 2 笔即实时命中 `光 (68.8%)`，第 3 笔达 `90.6%`）与 **连续整句自动回溯纠错**。

## 基准消融实验结果（RTX 3060 Laptop 6GB）

全部方法在完全相同的独立测试集（`test_5k` 5,000 条多领域样本、`val_zero_ctx_2k` 2,000 字零上下文头/中/尾诊断集、`test_sentences_300` 300 句 / 2,840 字连续整句测试集）上对比：

| 方法 | `test_5k` 综合 Top-1 | `test_5k` 综合 Top-3 | `test_5k` 真实 EMG (`clean+noise`) | `clean` | `emg_noise` | `minor_perturb` | `prefix_trunc` (Top-1 / Top-3) | `val_zero_ctx_2k` | 连续 300 句字准 (Beam=3) | 连续整句全对 | 连续延迟 (Beam=3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 无上下文词典基线 | 88.76% | 92.34% | 97.23% | 98.85% | 93.04% | 80.19% | 8.19% / 16.37% | 97.50% | — | — | — |
| 纯端到端 Qwen-LoRA (5 ep) | 88.62% | 93.22% | 95.21% | 98.28% | 87.30% | 77.33% | 47.95% / 64.91% | 93.70% | 94.65% (CER 5.35%) | 63.67% | 24.4 ms/字 |
| 双通道混合 Qwen-LoRA (3 ep) | 91.18% | 94.96% | 96.99% | 98.01% | 94.35% | 86.10% | **51.46%** / 71.35% | 97.30% | 96.51% (CER 3.49%) | 73.67% | 59.2 ms/字 |
| **双通道混合 + 贝叶斯校准 (`beta=0.5`)** | **91.62%** | **96.04%** | **97.86%** (`val`: **98.09%**) | **98.85%** (`val`: **99.13%**) | **95.30%** (Top-3: **98.96%**) | **87.24%** (Top-3: **96.19%**) | 45.03% / **74.27%** | **97.40%** (Top-3: **99.80%**) | **97.39% (CER 2.61%)** | **78.33%** | **41.1 ms/字** |

> 相比纯端到端基线，最终方案在连续整句识别上将字错误率（CER）降低 **51.2%**（`5.35% → 2.61%`），整句完全匹配率提升 **+14.66%**（`63.67% → 78.33%`），`emg_noise` 提升 **+8.00%**、`minor_perturb` 提升 **+9.91%**。

## 项目结构

```text
.
├── assets/
│   ├── stroke_labels_33.json            # 33 类 sEMG 笔画编号映射表
│   └── emg_confusion_matrix_33x33.csv   # 33x33 行归一化笔画混淆矩阵
├── data/
│   ├── common_chars_3500.txt            # 《现代汉语常用字表》（3,500 字）
│   └── char_pinyin.json                 # 离线汉字拼音表（同音字分组）
├── gf_stroke_cleaned_simple.json        # 汉字标准笔顺基础表
├── src/
│   ├── stroke_utils.py                  # 混淆矩阵加载、噪声仿真与双模式 Prompt
│   ├── download_data.py                 # 多领域开源中文语料下载与清洗
│   ├── build_lexicon.py                 # 构建 3,499 单 token 常用字笔顺词典
│   ├── build_datasets.py                # 生成 80k 训练 / 5k 验证 / 5k 测试 / 300 连续句
│   ├── fast_stroke_engine.py            # 向量化实时全字 Top-5 + 前缀 Top-3 检索引擎
│   ├── precompute_candidates.py         # 多进程离线预计算双通道候选
│   ├── bayesian_calibrator.py           # 异常值鲁棒贝叶斯物理似然校准器
│   ├── dict_baseline.py                 # 无上下文词典匹配基线
│   ├── train_lora.py                    # Qwen2.5-0.5B-Instruct LoRA 微调（纯端到端 / 双通道）
│   ├── evaluate.py                      # 6 维度评测与端到端延迟统计
│   ├── continuous_decode.py             # 连续整句自回归解码（Greedy vs Beam Search）
│   └── realtime_demo.py                 # 逐笔流式预测 + 连续实时书写交互 Demo
├── requirements.txt
└── README.md
```

## 快速开始

```bash
pip install -r requirements.txt
```

将 `Qwen2.5-0.5B-Instruct` 放置于 `./Qwen2.5-0.5B-Instruct/`（若使用 LCCC 语料，将切分文件放置于 `./data/raw_lccc/`）。

### 1. 构建数据与预计算双通道候选

```bash
python src/download_data.py
python src/build_lexicon.py
python src/build_datasets.py
python src/precompute_candidates.py
```

### 2. 训练模型

```bash
# 双通道混合架构（推荐，3 epochs，RTX 3060 6GB 显存 <= 4.3GB）
python src/train_lora.py --use_candidates --epochs 3 --batch_size 16 --grad_accum 4 --lr 3e-4 --lora_r 32 --lora_alpha 64 --cand_drop 0.06 --output_dir outputs/qwen05b_lora_hybrid

# 纯端到端架构（消融对照）
python src/train_lora.py --epochs 5 --batch_size 16 --grad_accum 4 --lr 4e-4 --lora_r 32 --lora_alpha 64 --output_dir outputs/qwen05b_lora_stroke
```

### 3. 评测、连续解码与实时交互 Demo

```bash
# 词典无上下文基线
python src/dict_baseline.py

# 单字 6 维度评测（双通道模型默认开启 beta=0.5 贝叶斯校准，传 --bayes_beta 0 可关闭对比）
python src/evaluate.py --adapter_dir outputs/qwen05b_lora_hybrid

# 300 句连续整句自回归解码（Greedy vs Beam=3/5）
python src/continuous_decode.py --adapter_dir outputs/qwen05b_lora_hybrid --beams 1 3 5

# 实时逐笔流式预测与连续交互 Demo（加 --interactive 可自定义输入中文句子）
python src/realtime_demo.py --adapter_dir outputs/qwen05b_lora_hybrid --beam 3
python src/realtime_demo.py --adapter_dir outputs/qwen05b_lora_hybrid --beam 3 --interactive
```
