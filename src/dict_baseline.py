"""Confusion-Matrix-Weighted Edit Distance Dictionary Baseline.

Matches observed LLM stroke sequences against the common-character lexicon using
log-likelihood costs derived directly from the 33x33 sEMG confusion matrix
(projected onto the 32 downstream stroke names where 左点/右点 -> 点).
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from stroke_utils import (
    PROJECT_ROOT,
    emg_id_to_llm_stroke,
    load_exact_confusion_matrix,
    load_stroke_labels,
)


def build_llm_stroke_cost_matrix(eps: float = 1e-4) -> Tuple[List[str], Dict[str, int], np.ndarray]:
    """Project 33x33 EMG confusion matrix into 32x32 LLM stroke substitution cost matrix -log P(obs | true)."""
    id_to_stroke, _ = load_stroke_labels()
    cm33 = load_exact_confusion_matrix()

    llm_names: List[str] = []
    emg_to_llm_idx: Dict[int, int] = {}
    name_to_idx: Dict[str, int] = {}
    for eid in range(33):
        lname = emg_id_to_llm_stroke(eid, id_to_stroke)
        if lname not in name_to_idx:
            name_to_idx[lname] = len(llm_names)
            llm_names.append(lname)
        emg_to_llm_idx[eid] = name_to_idx[lname]

    n_llm = len(llm_names)
    # Aggregate P(obs_llm | true_llm); weight 右点(2):0.85, 左点(3):0.15 for 点
    emg_prior = np.ones(33, dtype=np.float64)
    emg_prior[2] = 0.85
    emg_prior[3] = 0.15

    proj = np.zeros((n_llm, n_llm), dtype=np.float64)
    denom = np.zeros(n_llm, dtype=np.float64)
    for r in range(33):
        lr = emg_to_llm_idx[r]
        w = emg_prior[r]
        denom[lr] += w
        for c in range(33):
            lc = emg_to_llm_idx[c]
            proj[lr, lc] += w * cm33[r, c]
    proj /= denom[:, None]

    # Small smoothing for log-likelihood stability
    proj = (1.0 - eps) * proj + eps / n_llm
    cost = -np.log(proj)
    return llm_names, name_to_idx, cost


class WeightedStrokeMatcher:
    def __init__(self, lexicon_path: Path = PROJECT_ROOT / "data" / "lexicon_3498.json") -> None:
        with open(lexicon_path, "r", encoding="utf-8") as f:
            lex = json.load(f)
        self.llm_names, self.name_to_idx, self.sub_cost = build_llm_stroke_cost_matrix()
        self.ins_cost = 4.8
        self.del_cost = 4.8
        self.swap_cost = 3.2

        # Group lexicon by length & exact stroke sequence for fast matching
        self.entries: List[Tuple[str, Tuple[int, ...], float]] = []
        self.exact_index: Dict[Tuple[int, ...], List[str]] = defaultdict(list)
        self.by_len: Dict[int, List[Tuple[str, Tuple[int, ...], float]]] = defaultdict(list)

        chars_map = lex["chars"]
        max_freq = max(v["train_freq"] for v in chars_map.values())
        for ch, rec in chars_map.items():
            seq = tuple(self.name_to_idx[s] for s in rec["llm_strokes"])
            # Tiny frequency tie-breaker (only breaks ties for identical cost, e.g. 工/土/士)
            freq_bonus = 0.02 * np.log1p(rec["train_freq"]) / np.log1p(max_freq)
            item = (ch, seq, freq_bonus)
            self.entries.append(item)
            self.exact_index[seq].append(ch)
            self.by_len[len(seq)].append(item)

    def _damerau_cost(self, ref: Tuple[int, ...], obs: Tuple[int, ...], upper_bound: float) -> float:
        n, m = len(ref), len(obs)
        if abs(n - m) * self.del_cost > upper_bound:
            return upper_bound + 1.0

        # Fast path when lengths equal: check pure substitution cost first
        sub = self.sub_cost
        if n == m:
            direct = 0.0
            for i in range(n):
                direct += sub[ref[i], obs[i]]
                if direct > upper_bound + self.swap_cost:
                    break
            else:
                if direct < 3.0:
                    return direct

        # Full Damerau-Levenshtein DP with confusion-matrix substitution costs
        prev2 = None
        prev = [j * self.ins_cost for j in range(m + 1)]
        for i in range(1, n + 1):
            ri = ref[i - 1]
            curr = [i * self.del_cost] + [0.0] * m
            row_min = curr[0]
            for j in range(1, m + 1):
                oj = obs[j - 1]
                best = prev[j] + self.del_cost
                c_ins = curr[j - 1] + self.ins_cost
                if c_ins < best:
                    best = c_ins
                c_sub = prev[j - 1] + sub[ri, oj]
                if c_sub < best:
                    best = c_sub
                if i > 1 and j > 1 and ri == obs[j - 2] and ref[i - 2] == oj:
                    c_sw = prev2[j - 2] + self.swap_cost
                    if c_sw < best:
                        best = c_sw
                curr[j] = best
                if best < row_min:
                    row_min = best
            if row_min > upper_bound:
                return upper_bound + 1.0
            prev2 = prev
            prev = curr
        return prev[m]

    def predict_topk(self, obs_strokes: Sequence[str], k: int = 5) -> List[Tuple[str, float]]:
        obs = tuple(self.name_to_idx[s] for s in obs_strokes if s in self.name_to_idx)
        m = len(obs)
        if m == 0:
            return []

        heap: List[Tuple[float, str]] = []
        seen_exact = set()
        worst = 1e9
        sub = self.sub_cost

        # 1. Evaluate exact-match candidates first to tighten upper bound immediately
        if obs in self.exact_index:
            exact_cost = sum(sub[s, s] for s in obs)
            for ch in self.exact_index[obs]:
                seen_exact.add(ch)
                # look up bonus quickly via by_len? store bonus map
            for ch, ref, freq_bonus in self.by_len.get(m, []):
                if ch in seen_exact:
                    score = exact_cost - freq_bonus
                    heap.append((score, ch))
            heap.sort(key=lambda x: x[0])
            if len(heap) > k:
                heap = heap[:k]
            if len(heap) == k:
                worst = heap[-1][0]

        # 2. Search candidates within length delta <= 2 (skipping length deltas > worst)
        for delta in (0, -1, 1, -2, 2):
            if abs(delta) * self.del_cost > worst + 0.05:
                continue
            for ch, ref, freq_bonus in self.by_len.get(m + delta, []):
                if delta == 0 and ch in seen_exact:
                    continue
                c = self._damerau_cost(ref, obs, worst + freq_bonus)
                score = c - freq_bonus
                if len(heap) < k:
                    heap.append((score, ch))
                    heap.sort(key=lambda x: x[0])
                    if len(heap) == k:
                        worst = heap[-1][0]
                elif score < worst:
                    heap[-1] = (score, ch)
                    heap.sort(key=lambda x: x[0])
                    worst = heap[-1][0]
        return [(ch, round(sc, 4)) for sc, ch in heap]


def eval_split(matcher: WeightedStrokeMatcher, path: Path, name: str) -> dict:
    t0 = time.time()
    total = 0
    top1 = 0
    top3 = 0
    top5 = 0
    by_sc = defaultdict(lambda: [0, 0, 0, 0])  # total, t1, t3, t5

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            preds = [ch for ch, _ in matcher.predict_topk(o["strokes"], k=5)]
            tgt = o["target"]
            sc = o["scenario"]
            total += 1
            by_sc[sc][0] += 1
            if preds and preds[0] == tgt:
                top1 += 1
                by_sc[sc][1] += 1
            if tgt in preds[:3]:
                top3 += 1
                by_sc[sc][2] += 1
            if tgt in preds[:5]:
                top5 += 1
                by_sc[sc][3] += 1

    dt = time.time() - t0
    res = {
        "split": name,
        "total": total,
        "top1": round(top1 / total, 4),
        "top3": round(top3 / total, 4),
        "top5": round(top5 / total, 4),
        "elapsed_sec": round(dt, 2),
        "by_scenario": {
            sc: {
                "count": v[0],
                "top1": round(v[1] / v[0], 4),
                "top3": round(v[2] / v[0], 4),
                "top5": round(v[3] / v[0], 4),
            }
            for sc, v in sorted(by_sc.items())
        },
    }
    print(f"\n=== Dictionary Baseline [{name}] ({total} samples, {dt:.1f}s) ===")
    print(f"  Overall: Top-1={res['top1']*100:.2f}% | Top-3={res['top3']*100:.2f}% | Top-5={res['top5']*100:.2f}%")
    for sc, m in res["by_scenario"].items():
        print(f"  - {sc:15s} (n={m['count']:4d}): Top-1={m['top1']*100:.2f}% | Top-3={m['top3']*100:.2f}% | Top-5={m['top5']*100:.2f}%")
    return res


def main() -> None:
    matcher = WeightedStrokeMatcher()
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for name, fn in [
        ("val_5k", "val_5k.jsonl"),
        ("val_zero_ctx_2k", "val_zero_ctx_2k.jsonl"),
        ("test_5k", "test_5k.jsonl"),
    ]:
        results[name] = eval_split(matcher, PROJECT_ROOT / "data" / fn, name)

    # Representative showcase cases check
    print("\n=== Showcase Cases (Dictionary Prediction) ===")
    showcase_cases = [
        ("正常识别: 下大[雨]", ["横", "竖", "横折钩", "竖", "点", "点", "点", "点"], "雨"),
        ("轻微偏差: 大学[生]", ["撇", "横", "横", "竖", "横"], "生"),
        ("混淆字消歧: 安全[带](输入代)", ["撇", "竖", "横", "卧钩", "点"], "带"),
        ("信息不足: 稀[土]", ["横", "竖", "横"], "土"),
        ("早期预测: 床前明月[光]", ["点", "撇", "竖", "横"], "光"),
    ]
    for label, strokes, tgt in showcase_cases:
        preds = [ch for ch, _ in matcher.predict_topk(strokes, k=3)]
        print(f"  {label:28s} -> 词典预测: {'、'.join(preds)} (目标: {tgt})")

    with open(out_dir / "dict_baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
