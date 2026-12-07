"""Core utilities for 33-class sEMG stroke labels, row-normalized confusion matrix,
noise simulation, and unified Qwen2.5 prompt formatting.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LABELS_PATH = PROJECT_ROOT / "assets" / "stroke_labels_33.json"
CM_PATH = PROJECT_ROOT / "assets" / "emg_confusion_matrix_33x33.csv"

SYSTEM_PROMPT = "根据左侧上下文和当前字笔画序列，直接输出唯一对应的单个汉字。"

# Characters that genuinely use 横折折折钩 (16) rather than 横撇弯钩 (21)
_HZZZG_CHARS = set(
    "乃奶仍扔孕盈场扬汤杨肠畅荡疡炀伤?伤"
    "艿扔礽仍奶乃孕盈场扬杨肠汤畅荡烫疡"
)
# Characters that use 竖折折 (27) rather than 竖折撇 (29)
_SZZ_CHARS = set("鼎亚哑恶壶?")

# Characters whose 横撇|横钩 is clearly 横钩 (23) even without 宀/冖 prefix
_HG_EXTRA_CHARS = set(
    "买买卖实写军农皮波破被疲坡颇披彼玻婆菠跛"
    "尔你您称弥称玺深探爱受觉学荣劳营荧萤莹莺"
    "予预序舒野矛柔茅务雾骛茅予预豫抒野"
    "欠吹欢?饮软欧欲歌歉欺款欣歇炊"
    "定完实客室害容宽密富察宝宗审宪宣宿寄寂寒寓寝宁它守宅宇宏宋宜宛宠家安字官管"
    "冠冤冥冗写军农冠冢"
    "欠次资姿咨瓷盗"
)


def load_stroke_labels(path: Path = LABELS_PATH) -> Tuple[List[str], Dict[str, int]]:
    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    id_to_stroke = [meta["id_to_stroke"][str(i)] for i in range(33)]
    stroke_to_id = {name: i for i, name in enumerate(id_to_stroke)}
    return id_to_stroke, stroke_to_id


def load_exact_confusion_matrix(path: Path = CM_PATH) -> np.ndarray:
    """Load 33x33 row-normalized sEMG stroke confusion matrix."""
    rows: List[List[float]] = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert len(header) == 34, f"Expected 34 columns, got {len(header)}"
        for row in reader:
            vals = [float(x) for x in row[1:]]
            rows.append(vals)
    cm = np.array(rows, dtype=np.float64)
    assert cm.shape == (33, 33), f"Expected (33, 33), got {cm.shape}"
    # Ensure strict row normalization for numpy random choice
    cm = cm / cm.sum(axis=1, keepdims=True)
    return cm


def emg_id_to_llm_stroke(emg_id: int, id_to_stroke: Sequence[str]) -> str:
    """Map 33-class EMG output ID to downstream LLM stroke name.

    右点 (2) and 左点 (3) are merged into 点; all other 31 stroke names stay exact.
    """
    name = id_to_stroke[emg_id]
    if name in ("右点", "左点"):
        return "点"
    return name


def emg_ids_to_llm_strokes(emg_ids: Sequence[int], id_to_stroke: Sequence[str]) -> List[str]:
    return [emg_id_to_llm_stroke(i, id_to_stroke) for i in emg_ids]


def gf_strokes_to_emg_ids(
    char: str,
    gf_name_seq: Sequence[str],
    stroke_to_id: Dict[str, int],
) -> List[int]:
    """Deterministically convert gf_stroke_cleaned_simple.json stroke names
    to 33-class EMG stroke IDs (0..32) with no pipe-merged names.
    """
    n = len(gf_name_seq)
    if char == "乙":
        return [stroke_to_id["乙"]]

    # Detect 心-bottom pattern [..., '点2', '斜钩|卧钩', '点', '点']
    has_xin_bottom = (
        n >= 4
        and gf_name_seq[-4] == "点2"
        and gf_name_seq[-3] == "斜钩|卧钩"
        and gf_name_seq[-2] == "点"
        and gf_name_seq[-1] == "点"
    )
    xin_wg_pos = n - 3 if has_xin_bottom else -1

    # Detect 必-like pattern
    is_bi = char in ("必", "秘", "密", "蜜", "泌", "瑟", "蕊", "芯", "沁", "芯")

    emg_ids: List[int] = []
    for idx, s in enumerate(gf_name_seq):
        if s in stroke_to_id:
            emg_ids.append(stroke_to_id[s])
        elif s == "点":
            emg_ids.append(stroke_to_id["右点"])
        elif s == "点2":
            emg_ids.append(stroke_to_id["左点"])
        elif s == "竖弯":
            emg_ids.append(stroke_to_id["竖折"])
        elif s == "横折折|横折弯":
            emg_ids.append(stroke_to_id["横折折"])
        elif s == "斜钩|卧钩":
            if idx == xin_wg_pos or (is_bi and idx >= n - 4):
                emg_ids.append(stroke_to_id["卧钩"])
            else:
                emg_ids.append(stroke_to_id["斜钩"])
        elif s == "横折折折钩|横撇弯钩":
            if char in _HZZZG_CHARS:
                emg_ids.append(stroke_to_id["横折折折钩"])
            else:
                emg_ids.append(stroke_to_id["横撇弯钩"])
        elif s == "竖折撇|竖折折":
            if char in _SZZ_CHARS:
                emg_ids.append(stroke_to_id["竖折折"])
            else:
                emg_ids.append(stroke_to_id["竖折撇"])
        elif s == "横撇|横钩":
            # 宀 / 冖 prefix: ['点', '点2', '横撇|横钩'] or ['点2', '横撇|横钩']
            is_cover = (
                (idx >= 1 and gf_name_seq[idx - 1] == "点2")
                or (char in _HG_EXTRA_CHARS)
            )
            if is_cover and char not in ("永", "好", "水", "又", "多", "夕", "名", "发", "友", "反", "欢", "观", "对"):
                emg_ids.append(stroke_to_id["横钩"])
            else:
                emg_ids.append(stroke_to_id["横撇"])
        else:
            raise ValueError(f"Unmapped stroke '{s}' in char '{char}'")
    return emg_ids


def sample_emg_confusion(
    emg_ids: Sequence[int],
    cm_cdf: np.ndarray,
    rng: np.random.Generator,
) -> List[int]:
    """Sample observed 33-class EMG stroke IDs using the exact row-normalized CM."""
    if not emg_ids:
        return []
    u = rng.random(len(emg_ids))
    out: List[int] = []
    for s_id, r in zip(emg_ids, u):
        pred_id = int(np.searchsorted(cm_cdf[s_id], r, side="right"))
        if pred_id >= 33:
            pred_id = 32
        out.append(pred_id)
    return out


def apply_minor_perturbation(
    emg_ids: Sequence[int],
    rng: np.random.Generator,
) -> List[int]:
    """Apply 1 minor stroke-order / segmentation perturbation:
    - adjacent swap (writing habit order deviation)
    - single deletion (missed segmentation)
    - single insertion/duplication (over-segmentation)
    """
    seq = list(emg_ids)
    n = len(seq)
    if n <= 1:
        return seq

    op = rng.choice(["swap", "delete", "insert"], p=[0.45, 0.30, 0.25])
    if op == "swap" and n >= 2:
        # Try to find two distinct adjacent strokes
        candidates = [i for i in range(n - 1) if seq[i] != seq[i + 1]]
        if candidates:
            i = int(rng.choice(candidates))
            seq[i], seq[i + 1] = seq[i + 1], seq[i]
    elif op == "delete" and n >= 3:
        i = int(rng.integers(0, n))
        seq.pop(i)
    elif op == "insert":
        i = int(rng.integers(0, n))
        # Duplicate a stroke (common over-segmentation artifact) or insert a common basic stroke
        if rng.random() < 0.65:
            seq.insert(i, seq[i])
        else:
            basic_id = int(rng.choice([2, 3, 7, 11, 24]))  # 右点/左点/撇/横/竖
            seq.insert(i, basic_id)
    return seq


def apply_prefix_truncation(
    emg_ids: Sequence[int],
    rng: np.random.Generator,
) -> List[int]:
    """Keep 50%..80% prefix of strokes (at least 2 strokes) for early prediction."""
    seq = list(emg_ids)
    n = len(seq)
    if n <= 3:
        return seq
    ratio = rng.uniform(0.50, 0.80)
    keep = max(2, min(n - 1, int(round(n * ratio))))
    return seq[:keep]


def format_user_prompt(
    left_context: str,
    llm_strokes: Sequence[str],
    full_cands: Optional[Sequence[str]] = None,
    prefix_cands: Optional[Sequence[str]] = None,
) -> str:
    ctx_str = left_context if left_context else "无"
    stroke_str = " ".join(llm_strokes)
    lines = [
        f"左侧上下文：{ctx_str}",
        f"笔画序列：{stroke_str}",
    ]
    if full_cands is not None:
        lines.append(f"笔顺候选：{' '.join(full_cands) if full_cands else '无'}")
    if prefix_cands is not None:
        lines.append(f"前缀候选：{' '.join(prefix_cands) if prefix_cands else '无'}")
    return "\n".join(lines)


def build_chat_messages(
    left_context: str,
    llm_strokes: Sequence[str],
    target_char: Optional[str] = None,
    full_cands: Optional[Sequence[str]] = None,
    prefix_cands: Optional[Sequence[str]] = None,
) -> List[Dict[str, str]]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": format_user_prompt(
                left_context,
                llm_strokes,
                full_cands=full_cands,
                prefix_cands=prefix_cands,
            ),
        },
    ]
    if target_char is not None:
        msgs.append({"role": "assistant", "content": target_char})
    return msgs
