"""Outlier-robust Bayesian calibration combining Hybrid-LoRA contextual log-probabilities
with exact 33x33 sEMG physical stroke log-likelihoods (plus soft prefix & homophone channels).

Zero extra model parameters, zero retraining, and < 0.05 ms overhead per character
(reuses the physical stroke costs already computed by FastStrokeEngine).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch


class OutlierRobustBayesianCalibrator:
    """Fuses log P_LLM(c | ctx, strokes, cands) with bounded physical stroke log-likelihoods:

        score(c) = log P_LLM(c) + beta * ell_phys(c)

    where ell_phys(c) is derived from the exact 33x33 confusion-matrix Damerau-Levenshtein cost:
      - Full stroke candidates (Top-K):  -min(cost(c) - c_min, cap)
      - Prefix candidates (early pred):  -min(pref_pen, cap)
      - Homophones of Top-2 matches:     -min(d_base + homo_pen, cap)  (only when ctx_len >= 2)
      - All other characters (outlier):  -cap
    """

    def __init__(
        self,
        vocab_chars: Sequence[str],
        chars_map: Dict[str, dict],
        beta: float = 0.5,
        cap: float = 7.0,
        pref_pen: float = 3.5,
        homo_pen: float = 4.2,
    ) -> None:
        self.beta = float(beta)
        self.cap = float(cap)
        self.pref_pen = float(pref_pen)
        self.homo_pen = float(homo_pen)
        self.vocab_size = len(vocab_chars)
        self.char_to_vidx = {c: i for i, c in enumerate(vocab_chars)}
        self.homo_vidxs: Dict[str, List[int]] = {
            c: [self.char_to_vidx[h] for h in rec.get("homophones", []) if h in self.char_to_vidx]
            for c, rec in chars_map.items()
        }

    def build_bonus_vector(
        self,
        full_scored: Sequence[Tuple[str, float]],
        prefix_scored: Sequence[Tuple[str, float]],
        ctx_len: int,
    ) -> np.ndarray:
        """Return additive calibration vector delta_logp of shape [V] in float32.

        Values lie in [-beta * cap, 0.0], with 0.0 for the minimum-cost physical match.
        """
        bonus = np.full(self.vocab_size, -self.beta * self.cap, dtype=np.float32)
        if self.beta <= 0.0:
            bonus.fill(0.0)
            return bonus

        if full_scored:
            cmin = full_scored[0][1]
            for ch, cost in full_scored:
                v = self.char_to_vidx.get(ch)
                if v is not None:
                    d = min(max(cost - cmin, 0.0), self.cap)
                    val = -self.beta * d
                    if val > bonus[v]:
                        bonus[v] = val

            # Soft homophone channel when sufficient left context is present
            if ctx_len >= 2:
                for ch, cost in full_scored[:2]:
                    d_base = max(cost - cmin, 0.0)
                    h_pen = min(d_base + self.homo_pen, self.cap)
                    val = -self.beta * h_pen
                    for hv in self.homo_vidxs.get(ch, ()):
                        if val > bonus[hv]:
                            bonus[hv] = val

        if ctx_len >= 1 and prefix_scored:
            p_val = -self.beta * min(self.pref_pen, self.cap)
            for ch, _ in prefix_scored:
                v = self.char_to_vidx.get(ch)
                if v is not None and p_val > bonus[v]:
                    bonus[v] = p_val

        return bonus

    def calibrate_log_probs(
        self,
        llm_log_probs: torch.Tensor,
        full_scored: Sequence[Tuple[str, float]],
        prefix_scored: Sequence[Tuple[str, float]],
        ctx_len: int,
    ) -> torch.Tensor:
        """Apply calibration to 1D or 2D [B, V] log_probs tensor and re-normalize to log_softmax."""
        if self.beta <= 0.0:
            return llm_log_probs
        bonus_np = self.build_bonus_vector(full_scored, prefix_scored, ctx_len)
        bonus = torch.from_numpy(bonus_np).to(device=llm_log_probs.device, dtype=llm_log_probs.dtype)
        return torch.log_softmax(llm_log_probs + bonus, dim=-1)
