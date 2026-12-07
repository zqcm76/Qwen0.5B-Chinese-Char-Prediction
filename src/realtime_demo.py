"""Real-time interactive sEMG stroke-to-Chinese-character CLI demo.

Demonstrates two real-time interaction modes (< 15-25 ms latency):
  1. Stroke-by-stroke streaming prediction: live Top-3 candidate updates after EVERY
     single stroke arrives, enabling early acceptance before completing all strokes.
  2. Continuous multi-character Beam Search writing: feeds simulated noisy 33x33 sEMG
     strokes character by character and shows live sentence output with automatic
     contextual retro-correction.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import List, Tuple

import numpy as np
import torch

from continuous_decode import ContinuousStrokeDecoder
from stroke_utils import (
    PROJECT_ROOT,
    emg_ids_to_llm_strokes,
    load_exact_confusion_matrix,
    load_stroke_labels,
    sample_emg_confusion,
)


def stream_single_char(
    decoder: ContinuousStrokeDecoder,
    left_context: str,
    full_strokes: List[str],
    target: str = "",
) -> None:
    """Simulate real-time stroke-by-stroke arrival and print live Top-3 predictions."""
    print(f"\n--- 逐笔实时流式预测 | 上文: '{left_context or '无'}' | 目标: '{target}' ({len(full_strokes)} 笔) ---")
    for step in range(1, len(full_strokes) + 1):
        prefix_s = full_strokes[:step]
        t0 = time.perf_counter()
        full_sc, pref_sc = (None, None)
        if decoder.engine is not None:
            full_sc = decoder.engine.query_full(prefix_s, k=15)
            pref_sc = decoder.engine.query_prefix(prefix_s, k=5, exclude=[c for c, _ in full_sc])
        top3 = decoder.batch_topk_logprobs(
            [left_context], prefix_s, k=3, full_scored=full_sc, prefix_scored=pref_sc
        )[0]
        ms = (time.perf_counter() - t0) * 1000.0
        top3_str = "  ".join(f"{ch}({math.exp(lp)*100:4.1f}%)" for ch, lp in top3)
        hit = " [HIT]" if target and top3[0][0] == target else ""
        print(f"  第 {step:2d} 笔 [{prefix_s[-1]:4s}] -> {top3_str}  ({ms:5.1f} ms){hit}")


def stream_continuous_sentence(
    decoder: ContinuousStrokeDecoder,
    text: str,
    chars_map: dict,
    id_to_stroke: List[str],
    cm_cdf: np.ndarray,
    rng: np.random.Generator,
    beam_size: int = 3,
) -> None:
    """Simulate continuous noisy sEMG writing of a Chinese sentence with Beam Search."""
    print(f"\n=== 连续实时书写仿真 (Beam={beam_size}) | 目标句: {text} ===")
    beams: List[Tuple[float, str]] = [(0.0, "")]
    for idx, ch in enumerate(text):
        if ch not in chars_map:
            print(f"  [跳过字表外字符: {ch}]")
            continue
        gt_emg = chars_map[ch]["emg_ids"]
        gt_llm = chars_map[ch]["llm_strokes"]
        obs_emg = sample_emg_confusion(gt_emg, cm_cdf, rng)
        obs_llm = emg_ids_to_llm_strokes(obs_emg, id_to_stroke)
        n_err = sum(1 for a, b in zip(gt_llm, obs_llm) if a != b)

        t0 = time.perf_counter()
        full_sc, pref_sc = (None, None)
        if decoder.engine is not None:
            full_sc = decoder.engine.query_full(obs_llm, k=15)
            pref_sc = decoder.engine.query_prefix(obs_llm, k=5, exclude=[c for c, _ in full_sc])
        ctxs = [b[1] for b in beams]
        topk_list = decoder.batch_topk_logprobs(
            ctxs, obs_llm, k=beam_size, full_scored=full_sc, prefix_scored=pref_sc
        )
        next_beams: List[Tuple[float, str]] = []
        for (sc, pref), cands in zip(beams, topk_list):
            for c_ch, lp in cands:
                next_beams.append((sc + lp, pref + c_ch))
        next_beams.sort(key=lambda x: -x[0])
        beams = next_beams[:beam_size]
        ms = (time.perf_counter() - t0) * 1000.0

        noise_tag = f"EMG错{n_err}笔" if n_err > 0 else "无误笔"
        print(f"  字 {idx+1:2d} [{ch}] ({noise_tag:5s}) -> 实时输出: {beams[0][1]}  ({ms:5.1f} ms)")

    print(f"  >> 最终输出: {beams[0][1]} | 整句一致: {'YES' if beams[0][1] == text else 'NO'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--adapter_dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "qwen05b_lora_hybrid"),
    )
    parser.add_argument("--beam", type=int, default=3)
    parser.add_argument("--interactive", action="store_true", help="Enter interactive loop to test custom sentences")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decoder = ContinuousStrokeDecoder(args.adapter_dir, device)

    with open(PROJECT_ROOT / "data" / "lexicon_3498.json", "r", encoding="utf-8") as f:
        chars_map = json.load(f)["chars"]
    id_to_stroke, _ = load_stroke_labels()
    cm = load_exact_confusion_matrix()
    cm_cdf = np.cumsum(cm, axis=1)
    cm_cdf[:, -1] = 1.0
    rng = np.random.default_rng(args.seed)

    # Warmup GPU once
    decoder.batch_topk_logprobs([""], ["横"], k=1, full_cands=["一"] if decoder.use_candidates else None, prefix_cands=[] if decoder.use_candidates else None)

    if not args.interactive:
        # 1. Stroke-by-stroke early prediction showcase
        stream_single_char(decoder, "床前明月", chars_map["光"]["llm_strokes"], target="光")
        stream_single_char(decoder, "下大", chars_map["雨"]["llm_strokes"], target="雨")

        # 2. Continuous sentence showcase (including ambiguous 稀土地 where 土/士/工 collide!)
        for sent in ["你好世界", "稀土地资源", "大学生系好安全带", "床前明月光"]:
            stream_continuous_sentence(decoder, sent, chars_map, id_to_stroke, cm_cdf, rng, beam_size=args.beam)
        return

    print("\n进入实时交互模式：输入任意中文句子（模拟 33x33 sEMG 噪声并实时连续解码），输入 q 退出。")
    while True:
        try:
            line = input("\n请输入测试中文句子 > ").strip()
        except EOFError:
            break
        if not line or line.lower() == "q":
            break
        stream_continuous_sentence(decoder, line, chars_map, id_to_stroke, cm_cdf, rng, beam_size=args.beam)


if __name__ == "__main__":
    main()
