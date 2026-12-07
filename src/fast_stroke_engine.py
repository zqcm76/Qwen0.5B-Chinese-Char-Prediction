"""Ultra-fast vectorized NumPy stroke retrieval engine for real-time interaction (< 2 ms/char).

Provides two real-time candidate channels derived from the exact 33x33 sEMG confusion matrix:
  1. Full-character candidates (Top-K): vectorized exact-length substitution + fast 1-edit
     (insertion / deletion / adjacent swap) Damerau-Levenshtein scoring.
  2. Prefix candidates (Top-K): vectorized prefix-matching over longer characters (len > m)
     with mild order-jitter tolerance, enabling real-time stroke-by-stroke early prediction.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from dict_baseline import build_llm_stroke_cost_matrix
from stroke_utils import PROJECT_ROOT


class FastStrokeEngine:
    """Vectorized confusion-matrix stroke matcher designed for < 2 ms/char real-time queries."""

    def __init__(self, lexicon_path: Path = PROJECT_ROOT / "data" / "lexicon_3498.json") -> None:
        with open(lexicon_path, "r", encoding="utf-8") as f:
            lex = json.load(f)

        self.llm_names, self.name_to_idx, sub_cost = build_llm_stroke_cost_matrix()
        self.sub_cost = sub_cost.astype(np.float32)  # [32, 32]
        self.ins_cost = np.float32(4.8)
        self.del_cost = np.float32(4.8)
        self.swap_cost = np.float32(3.2)

        chars_map = lex["chars"]
        max_freq = max(v["train_freq"] for v in chars_map.values())

        # Group sequences by exact length into contiguous NumPy arrays for vectorized lookup
        tmp_chars: Dict[int, List[str]] = defaultdict(list)
        tmp_seqs: Dict[int, List[List[int]]] = defaultdict(list)
        tmp_bonus: Dict[int, List[float]] = defaultdict(list)

        self.all_chars: List[str] = []
        self.char_to_seq: Dict[str, Tuple[int, ...]] = {}
        self.char_bonus: Dict[str, float] = {}

        for ch, rec in chars_map.items():
            seq = [self.name_to_idx[s] for s in rec["llm_strokes"]]
            bonus = float(0.02 * np.log1p(rec["train_freq"]) / np.log1p(max_freq))
            L = len(seq)
            tmp_chars[L].append(ch)
            tmp_seqs[L].append(seq)
            tmp_bonus[L].append(bonus)
            self.all_chars.append(ch)
            self.char_to_seq[ch] = tuple(seq)
            self.char_bonus[ch] = bonus

        self.lengths = sorted(tmp_chars.keys())
        self.max_len = max(self.lengths)
        self.len_chars: Dict[int, List[str]] = {}
        self.len_mat: Dict[int, np.ndarray] = {}      # [N_L, L] int32
        self.len_bonus: Dict[int, np.ndarray] = {}    # [N_L] float32
        self.len_hist: Dict[int, np.ndarray] = {}     # [N_L, 32] int16 (stroke multiset for fast L1 filter)

        n_s = len(self.llm_names)
        for L in self.lengths:
            mat = np.array(tmp_seqs[L], dtype=np.int32)
            self.len_chars[L] = tmp_chars[L]
            self.len_mat[L] = mat
            self.len_bonus[L] = np.array(tmp_bonus[L], dtype=np.float32)
            hist = np.zeros((len(mat), n_s), dtype=np.int16)
            for j in range(L):
                hist[np.arange(len(mat)), mat[:, j]] += 1
            self.len_hist[L] = hist

        # Prefix table for fast vectorized prefix matching (all chars with len >= 3, padded to max_len)
        self.prefix_chars: List[str] = []
        self.prefix_lens: List[int] = []
        self.prefix_bonus_list: List[float] = []
        pref_rows: List[List[int]] = []
        for L in self.lengths:
            if L < 3:
                continue
            mat = self.len_mat[L]
            for i, ch in enumerate(self.len_chars[L]):
                self.prefix_chars.append(ch)
                self.prefix_lens.append(L)
                self.prefix_bonus_list.append(float(self.len_bonus[L][i]))
                row = mat[i].tolist() + [0] * (self.max_len - L)
                pref_rows.append(row)
        self.prefix_mat = np.array(pref_rows, dtype=np.int32)           # [N_p, max_len]
        self.prefix_len_arr = np.array(self.prefix_lens, dtype=np.int32)
        self.prefix_bonus_arr = np.array(self.prefix_bonus_list, dtype=np.float32)

    def _damerau_dp(self, ref: Sequence[int], obs: Sequence[int], upper: float) -> float:
        n, m = len(ref), len(obs)
        sub = self.sub_cost
        del_c = float(self.del_cost)
        ins_c = float(self.ins_cost)
        sw_c = float(self.swap_cost)
        prev2 = None
        prev = [j * ins_c for j in range(m + 1)]
        for i in range(1, n + 1):
            ri = ref[i - 1]
            curr = [i * del_c] + [0.0] * m
            rmin = curr[0]
            for j in range(1, m + 1):
                oj = obs[j - 1]
                best = prev[j] + del_c
                ci = curr[j - 1] + ins_c
                if ci < best:
                    best = ci
                cs = prev[j - 1] + float(sub[ri, oj])
                if cs < best:
                    best = cs
                if i > 1 and j > 1 and ri == obs[j - 2] and ref[i - 2] == oj:
                    cw = prev2[j - 2] + sw_c
                    if cw < best:
                        best = cw
                curr[j] = best
                if best < rmin:
                    rmin = best
            if rmin > upper:
                return upper + 1.0
            prev2 = prev
            prev = curr
        return prev[m]

    def query_full(self, obs_strokes: Sequence[str], k: int = 5) -> List[Tuple[str, float]]:
        """Return Top-K full-character matches (char, neg_log_lik_score) in ~1 ms."""
        obs_list = [self.name_to_idx[s] for s in obs_strokes if s in self.name_to_idx]
        m = len(obs_list)
        if m == 0:
            return []
        obs = np.array(obs_list, dtype=np.int32)
        obs_hist = np.bincount(obs, minlength=len(self.llm_names)).astype(np.int16)
        sub = self.sub_cost

        cand_scores: List[Tuple[float, str]] = []

        # 1. Exact-length vectorized substitution (covers clean & emg_noise in ~0.05 ms!)
        if m in self.len_mat:
            mat = self.len_mat[m]
            bon = self.len_bonus[m]
            # Vectorized sum of sub_cost[mat[:, j], obs[j]]
            sub_scores = sub[mat, obs[None, :]].sum(axis=1)
            scores = sub_scores - bon
            top_n = min(k + 8, len(scores))
            top_idx = np.argpartition(scores, top_n - 1)[:top_n]
            for idx in top_idx:
                cand_scores.append((float(scores[idx]), self.len_chars[m][int(idx)]))

            # Vectorized 1-adjacent-swap check ONLY for candidates whose stroke multiset is very close
            # (catches adjacent stroke-order swaps cleanly without full DP!)
            if m >= 2:
                l1 = np.abs(self.len_hist[m] - obs_hist[None, :]).sum(axis=1)
                close_idx = np.where(l1 <= 4)[0]
                if len(close_idx) > 0:
                    # Only refine those whose substitution score > 2.5 (i.e. not already exact)
                    for idx in close_idx:
                        if sub_scores[idx] > 2.5:
                            dp_c = self._damerau_dp(mat[idx], obs_list, 15.0)
                            sc = dp_c - float(bon[idx])
                            if sc < float(scores[idx]):
                                cand_scores.append((sc, self.len_chars[m][int(idx)]))

        # Sort current best to set tight upper bound for L-1 and L+1
        best_by_char: Dict[str, float] = {}
        for sc, ch in cand_scores:
            if ch not in best_by_char or sc < best_by_char[ch]:
                best_by_char[ch] = sc
        sorted_now = sorted(best_by_char.items(), key=lambda x: x[1])
        worst_k = sorted_now[k - 1][1] if len(sorted_now) >= k else 1e9

        # 2. Fast L-1 (over-segmentation insertion) and L+1 (missed stroke deletion)
        # Only inspect candidates with small stroke-multiset L1 distance (massive speedup!)
        if worst_k > float(self.del_cost) - 0.5:
            for delta in (-1, 1):
                L = m + delta
                if L not in self.len_mat:
                    continue
                l1 = np.abs(self.len_hist[L] - obs_hist[None, :]).sum(axis=1)
                # For 1 ins/del + up to 2 EMG substitutions, multiset L1 <= 5
                near = np.where(l1 <= 5)[0]
                if len(near) == 0:
                    near = np.argsort(l1)[:15]
                mat = self.len_mat[L]
                bon = self.len_bonus[L]
                for idx in near:
                    dp_c = self._damerau_dp(mat[idx], obs_list, worst_k + float(bon[idx]) + 0.05)
                    sc = dp_c - float(bon[idx])
                    ch = self.len_chars[L][int(idx)]
                    if ch not in best_by_char or sc < best_by_char[ch]:
                        best_by_char[ch] = sc

            sorted_now = sorted(best_by_char.items(), key=lambda x: x[1])
            worst_k = sorted_now[k - 1][1] if len(sorted_now) >= k else 1e9

        # 3. Fallback L-2 / L+2 only if fewer than k decent candidates (e.g. very noisy short strokes)
        if worst_k > 2.0 * float(self.del_cost):
            for delta in (-2, 2):
                L = m + delta
                if L not in self.len_mat:
                    continue
                l1 = np.abs(self.len_hist[L] - obs_hist[None, :]).sum(axis=1)
                near = np.argsort(l1)[:20]
                mat = self.len_mat[L]
                bon = self.len_bonus[L]
                for idx in near:
                    dp_c = self._damerau_dp(mat[idx], obs_list, worst_k + float(bon[idx]) + 0.05)
                    sc = dp_c - float(bon[idx])
                    ch = self.len_chars[L][int(idx)]
                    if ch not in best_by_char or sc < best_by_char[ch]:
                        best_by_char[ch] = sc

        final = sorted(best_by_char.items(), key=lambda x: x[1])[:k]
        return [(ch, round(sc, 3)) for ch, sc in final]

    def query_prefix(
        self,
        obs_strokes: Sequence[str],
        k: int = 3,
        exclude: Sequence[str] = (),
    ) -> List[Tuple[str, float]]:
        """Return Top-K longer characters (len > m) whose prefix matches obs_strokes.

        Uses vectorized exact-prefix confusion cost plus 1-stroke shift tolerance
        (handles partial strokes with missing leading/middle stroke, e.g. 光).
        """
        obs_list = [self.name_to_idx[s] for s in obs_strokes if s in self.name_to_idx]
        m = len(obs_list)
        if m < 2 or m >= self.max_len:
            return []

        obs = np.array(obs_list, dtype=np.int32)
        valid_mask = self.prefix_len_arr > m
        idxs = np.where(valid_mask)[0]
        if len(idxs) == 0:
            return []

        sub = self.sub_cost
        pmat = self.prefix_mat[idxs, :m]  # [N_valid, m]
        # Exact prefix substitution cost
        cost0 = sub[pmat, obs[None, :]].sum(axis=1)

        # Also check 1-shifted prefix (if first stroke was missed/reordered, e.g. 点撇竖横 vs 竖点撇横)
        valid_shift = self.prefix_len_arr[idxs] >= m + 1
        cost_best = cost0.copy()
        if np.any(valid_shift):
            s_idxs = idxs[valid_shift]
            pmat_s = self.prefix_mat[s_idxs, 1 : m + 1]
            cost1 = sub[pmat_s, obs[None, :]].sum(axis=1) + 1.8
            cost_best[valid_shift] = np.minimum(cost_best[valid_shift], cost1)

        # Slight preference for higher-frequency characters & moderately longer characters
        len_pen = 0.08 * (self.prefix_len_arr[idxs] - m).astype(np.float32)
        scores = cost_best + len_pen - 15.0 * self.prefix_bonus_arr[idxs]

        excl = set(exclude)
        top_n = min(k + len(excl) + 10, len(scores))
        order = np.argpartition(scores, top_n - 1)[:top_n]
        order = order[np.argsort(scores[order])]

        out: List[Tuple[str, float]] = []
        for oi in order:
            ch = self.prefix_chars[int(idxs[oi])]
            if ch in excl:
                continue
            out.append((ch, round(float(scores[oi]), 3)))
            if len(out) >= k:
                break
        return out

    def query_both(
        self,
        obs_strokes: Sequence[str],
        k_full: int = 5,
        k_prefix: int = 3,
    ) -> Tuple[List[str], List[str]]:
        full = [ch for ch, _ in self.query_full(obs_strokes, k=k_full)]
        pref = [ch for ch, _ in self.query_prefix(obs_strokes, k=k_prefix, exclude=full)]
        return full, pref


def benchmark() -> None:
    eng = FastStrokeEngine()
    val_path = PROJECT_ROOT / "data" / "val_5k.jsonl"
    rows = [json.loads(line) for line in open(val_path, "r", encoding="utf-8")]

    t0 = time.time()
    by_sc = defaultdict(lambda: [0, 0, 0, 0, 0])  # n, full_t1, full_t5, union_t8, pref_hit
    for r in rows:
        full, pref = eng.query_both(r["strokes"], k_full=5, k_prefix=3)
        tgt = r["target"]
        sc = r["scenario"]
        by_sc[sc][0] += 1
        if full and full[0] == tgt:
            by_sc[sc][1] += 1
        if tgt in full:
            by_sc[sc][2] += 1
        if tgt in full or tgt in pref:
            by_sc[sc][3] += 1
        if tgt in pref:
            by_sc[sc][4] += 1
    dt = time.time() - t0
    ms = dt / len(rows) * 1000.0
    print(f"FastStrokeEngine on val_5k ({len(rows)} samples): {dt:.2f}s ({ms:.2f} ms/char!)")
    for sc, v in sorted(by_sc.items()):
        n = v[0]
        print(
            f"  {sc:15s} (n={n:4d}): Full-Top1={v[1]/n*100:5.2f}% | "
            f"Full-Top5={v[2]/n*100:5.2f}% | Prefix-Top3={v[4]/n*100:5.2f}% | Union-Top8={v[3]/n*100:5.2f}%"
        )

    print("\nShowcase check:")
    cases = [
        ("下大[雨]", ["横", "竖", "横折钩", "竖", "点", "点", "点", "点"]),
        ("大学[生]", ["撇", "横", "横", "竖", "横"]),
        ("安全[带](输入代)", ["撇", "竖", "横", "卧钩", "点"]),
        ("稀[土]", ["横", "竖", "横"]),
        ("床前明月[光]", ["点", "撇", "竖", "横"]),
        ("你[好]", ["撇点", "撇", "提", "横撇", "弯钩", "横"]),
    ]
    for name, st in cases:
        full, pref = eng.query_both(st, k_full=5, k_prefix=3)
        print(f"  {name:18s} -> 笔顺候选:{' '.join(full)} | 前缀候选:{' '.join(pref)}")


if __name__ == "__main__":
    benchmark()
