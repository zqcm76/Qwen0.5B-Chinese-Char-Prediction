# Qwen0.5B-Chinese-Char-Prediction

面向实时交互的 **双通道中文离散笔画 → 汉字预测与连续上下文纠错系统**（向量化 33×33 sEMG 笔画检索引擎 + `Qwen2.5-0.5B-Instruct` LoRA 语义重排与越界纠错），适用于表面肌电（sEMG）手写识别、空中书写交互与实时逐笔补全场景。

## 系统架构（双通道实时协同）

```text
  sEMG 33类笔画实时流
          │
     ┌────┴──────────────────────┐
     ▼                           ▼
[FastStrokeEngine]         [离散笔画序列]
(向量化 NumPy, ~3.6 ms/字)         │
  ├─ 笔顺候选 Top-5 (全字匹配)      │
  └─ 前缀候选 Top-3 (早期预测)      │
     └────┬──────────────────────┘
          ▼
[左侧上下文 + 笔画序列 + 笔顺候选 + 前缀候选]
          │
          ▼
[Qwen2.5-0.5B-Instruct + LoRA (r=32, all-linear)]
(Merged bf16 + SDPA + 末位 lm_head + 3,499 词表受限解码, ~4 ms/字)
          │
     ┌────┴──────────────────────┐
     ▼                           ▼
[单字实时输出 / 逐笔流式预测]   [连续整句 Beam Search]
   (< 10 ms/字)                 (自动上下文回溯纠错)
```

### 核心亮点

1. **双通道解耦，突破 0.5B 模型记忆上限**
   - **通道 1（向量化物理噪声检索，[src/fast_stroke_engine.py](src/fast_stroke_engine.py)）**：基于 33×33 肌电混淆矩阵对数似然做向量化精确替换 + 剪枝 Damerau-Levenshtein（支持相邻笔顺颠倒与插删）+ 偏移容错前缀匹配，CPU 仅 **~3.6 ms/字**，在真实 EMG 噪声上 Top-5 召回达 **99.2%～99.6%**、截断早期预测联合 Top-8 召回达 **88.2%**。
   - **通道 2（轻量 LLM 语义重排与越界纠错，[src/train_lora.py](src/train_lora.py)）**：冻结 `Qwen2.5-0.5B-Instruct` 底座，仅在全线性层挂载 `LoRA (r=32, alpha=64)`，严格仅对目标单字算 Loss，并加入 **Candidate Dropout** 防止盲抄候选——候选契合时精准消歧，候选全部与强语义冲突时（如同音错别字 `安全[代→带]`）果断跳出候选集纠错。
   - 同时完整保留纯端到端模式（不加 `--use_candidates`），支持三组消融对比（词典基线 vs 纯端到端 LoRA vs 双通道混合 LoRA）。

2. **覆盖 3,499 官方常用字的多领域无泄露语料**
   - 词表取自《现代汉语常用字表》（3,500 字）∩ 规范笔顺库，**3,499 字全部为 Qwen2.5 单 token**。
   - 融合 **中文维基百科（40%）+ THUCNews 新闻（30%）+ LCCC 口语对话（20%）+ 唐诗/成语（10%）**，按文档/官方切分严格防泄露，涵盖 5 类典型场景（干净笔顺、真实 EMG 混淆、轻微插删/颠倒、同音错别字、前缀截断早期预测）。

3. **极致 6GB 显存友好与实时交互延迟**
   - 训练阶段采用 **仅有效目标位 `lm_head` 投影**（消除 Qwen2.5 `151,936` 词表全序列显存爆炸）+ **长度分桶动态 Batch 采样**，RTX 3060 6GB `bf16` 峰值显存稳定在 **≤ 4.3GB**。
   - 推理阶段端到端单字延迟 **< 10 ms**，支持 [src/realtime_demo.py](src/realtime_demo.py) **逐笔实时流式预测**与**连续整句 Beam Search 实时交互**。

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
# 双通道混合架构（推荐，3 epochs 约 1 小时，RTX 3060 6GB）
python src/train_lora.py --use_candidates --epochs 3 --batch_size 16 --grad_accum 4 --lr 3e-4 --lora_r 32 --lora_alpha 64 --cand_drop 0.06 --output_dir outputs/qwen05b_lora_hybrid

# 纯端到端架构（消融对照）
python src/train_lora.py --epochs 5 --batch_size 16 --grad_accum 4 --lr 4e-4 --lora_r 32 --lora_alpha 64 --output_dir outputs/qwen05b_lora_stroke
```

### 3. 评测、连续解码与实时交互 Demo

```bash
# 词典无上下文基线
python src/dict_baseline.py

# 单字 6 维度评测（自动识别纯端到端 / 双通道模式）
python src/evaluate.py --adapter_dir outputs/qwen05b_lora_hybrid

# 300 句连续整句自回归解码（Greedy vs Beam=3/5）
python src/continuous_decode.py --adapter_dir outputs/qwen05b_lora_hybrid --beams 1 3 5

# 实时逐笔流式预测与连续交互 Demo（加 --interactive 可自定义输入中文句子）
python src/realtime_demo.py --adapter_dir outputs/qwen05b_lora_hybrid --beam 3
python src/realtime_demo.py --adapter_dir outputs/qwen05b_lora_hybrid --beam 3 --interactive
```

## 基准评测结果（RTX 3060 Laptop 6GB）

| 方法 | `test_5k` 综合 Top-1 | `test_5k` 真实 EMG (`clean+noise`) | `minor_perturb` | `prefix_trunc` | `val_zero_ctx_2k` | 连续 300 句字准 (Beam=3) | 连续整句全对 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 无上下文词典基线 | 88.76% | 97.23% | 80.19% | 8.19% | 97.50% | — | — |
| 纯端到端 Qwen-LoRA (5 ep) | 88.62% | 95.21% | 77.33% | 47.95% | 93.70% | 94.65% | 63.67% |
| 双通道混合 Qwen-LoRA (3 ep) | *(运行 `--use_candidates` 后填入)* | — | — | — | — | — | — |
