"""Comprehensive 6-dimension evaluation for Qwen2.5-0.5B-Instruct LoRA stroke models
(supports Pure End-to-End, Dual-Channel Hybrid, and Outlier-Robust Bayesian Calibrated Hybrid)
with side-by-side comparison against the Dictionary Baseline and representative case studies.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from bayesian_calibrator import OutlierRobustBayesianCalibrator
from fast_stroke_engine import FastStrokeEngine
from stroke_utils import PROJECT_ROOT, build_chat_messages
from train_lora import load_jsonl, pretokenize_eval


def detect_use_candidates(adapter_dir: str, override: Optional[bool] = None) -> bool:
    if override is not None:
        return override
    meta_path = Path(adapter_dir) / "model_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return bool(meta.get("use_candidates", False))
    return False


@torch.inference_mode()
def evaluate_split(
    model,
    rows: List[dict],
    eval_items: List[Tuple[List[int], int, str, int]],
    vocab_token_ids: torch.Tensor,
    tid_to_vidx: Dict[int, int],
    pad_id: int,
    device: torch.device,
    engine: Optional[FastStrokeEngine] = None,
    calibrator: Optional[OutlierRobustBayesianCalibrator] = None,
    batch_size: int = 32,
) -> dict:
    model.eval()
    total = len(eval_items)
    top1 = 0
    top3 = 0
    zero_total = 0
    zero_top1 = 0
    emg_total = 0
    emg_top1 = 0
    by_sc = defaultdict(lambda: [0, 0, 0])
    per_char = defaultdict(lambda: [0, 0])
    use_cal = calibrator is not None and calibrator.beta > 0.0 and engine is not None

    t_stroke = 0.0
    t_llm = 0.0

    for start in range(0, total, batch_size):
        chunk = eval_items[start : start + batch_size]
        chunk_rows = rows[start : start + batch_size]
        max_len = max(len(x[0]) for x in chunk)
        bsz = len(chunk)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        last_pos = torch.zeros(bsz, dtype=torch.long, device=device)

        for i, (prefix, _, _, _) in enumerate(chunk):
            n = len(prefix)
            input_ids[i, :n] = torch.tensor(prefix, dtype=torch.long, device=device)
            attention_mask[i, :n] = 1
            last_pos[i] = n - 1

        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            last_hidden = hidden[torch.arange(bsz, device=device), last_pos]
            cand_logits = model.lm_head(last_hidden).index_select(1, vocab_token_ids).float()
            log_probs = torch.log_softmax(cand_logits, dim=-1)
        t_llm += time.perf_counter() - t0

        if use_cal:
            t1 = time.perf_counter()
            bonus_batch = np.empty((bsz, calibrator.vocab_size), dtype=np.float32)
            for i, r in enumerate(chunk_rows):
                full_sc = engine.query_full(r["strokes"], k=15)
                pref_sc = engine.query_prefix(r["strokes"], k=5, exclude=[c for c, _ in full_sc])
                bonus_batch[i] = calibrator.build_bonus_vector(full_sc, pref_sc, r["ctx_len"])
            t_stroke += time.perf_counter() - t1
            log_probs = log_probs + torch.from_numpy(bonus_batch).to(device=device)

        top3_vidx = torch.topk(log_probs, k=3, dim=-1).indices.cpu().tolist()

        for i, (_, tid, sc, ctx_len) in enumerate(chunk):
            gold_v = tid_to_vidx[tid]
            preds = top3_vidx[i]
            hit1 = int(preds[0] == gold_v)
            hit3 = int(gold_v in preds)
            top1 += hit1
            top3 += hit3
            by_sc[sc][0] += 1
            by_sc[sc][1] += hit1
            by_sc[sc][2] += hit3
            per_char[gold_v][0] += 1
            per_char[gold_v][1] += hit1
            if ctx_len == 0:
                zero_total += 1
                zero_top1 += hit1
            if sc in ("clean", "emg_noise"):
                emg_total += 1
                emg_top1 += hit1

    macro_acc = float(np.mean([v[1] / v[0] for v in per_char.values()])) if per_char else 0.0
    return {
        "total": total,
        "top1": round(top1 / max(total, 1), 4),
        "top3": round(top3 / max(total, 1), 4),
        "real_emg_top1": round(emg_top1 / max(emg_total, 1), 4) if emg_total else 0.0,
        "macro_acc": round(macro_acc, 4),
        "zero_ctx_total": zero_total,
        "zero_ctx_top1": round(zero_top1 / max(zero_total, 1), 4) if zero_total else 0.0,
        "llm_ms_per_char": round(t_llm / max(total, 1) * 1000.0, 2),
        "stroke_ms_per_char": round(t_stroke / max(total, 1) * 1000.0, 2),
        "by_scenario": {
            sc: {
                "count": v[0],
                "top1": round(v[1] / v[0], 4),
                "top3": round(v[2] / v[0], 4),
            }
            for sc, v in sorted(by_sc.items())
        },
    }


@torch.inference_mode()
def predict_single(
    model,
    tokenizer,
    vocab_chars: List[str],
    vocab_token_ids: torch.Tensor,
    left_context: str,
    strokes: List[str],
    device: torch.device,
    full_scored: Optional[List[Tuple[str, float]]] = None,
    prefix_scored: Optional[List[Tuple[str, float]]] = None,
    use_candidates: bool = False,
    calibrator: Optional[OutlierRobustBayesianCalibrator] = None,
    topk: int = 5,
):
    msgs = build_chat_messages(
        left_context,
        strokes,
        target_char=None,
        full_cands=[c for c, _ in full_scored[:5]] if (use_candidates and full_scored is not None) else None,
        prefix_cands=[c for c, _ in prefix_scored[:3]] if (use_candidates and prefix_scored is not None) else None,
    )
    prefix = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if not isinstance(prefix, list):
        prefix = prefix["input_ids"]
    inp = torch.tensor([prefix], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.model(input_ids=inp, use_cache=False).last_hidden_state[0, -1]
        cand = model.lm_head(hidden).index_select(0, vocab_token_ids).float()
        log_probs = torch.log_softmax(cand, dim=-1)
    if calibrator is not None and calibrator.beta > 0.0 and full_scored is not None:
        log_probs = calibrator.calibrate_log_probs(log_probs, full_scored, prefix_scored or [], len(left_context))
    probs = torch.exp(log_probs)
    vals, idxs = torch.topk(probs, k=topk)
    return [(vocab_chars[int(i)], round(float(v), 4)) for v, i in zip(vals, idxs)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--adapter_dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "qwen05b_lora_hybrid"),
    )
    parser.add_argument("--report_path", type=str, default=None)
    parser.add_argument("--use_candidates", action="store_true", default=None)
    parser.add_argument(
        "--bayes_beta",
        type=float,
        default=None,
        help="Physical likelihood calibration weight (default: 0.5 for hybrid, 0.0 for pure end-to-end)",
    )
    parser.add_argument("--bayes_cap", type=float, default=7.0)
    parser.add_argument("--bayes_pref_pen", type=float, default=3.5)
    parser.add_argument("--bayes_homo_pen", type=float, default=4.2)
    args = parser.parse_args()

    use_cands = detect_use_candidates(args.adapter_dir, args.use_candidates)
    beta = args.bayes_beta if args.bayes_beta is not None else (0.5 if use_cands else 0.0)
    suffix = f"_bayes{beta:.1f}" if beta > 0 else ""
    report_path = args.report_path or str(Path(args.adapter_dir) / f"eval_report{suffix}.json")

    mode_str = "Dual-Channel Hybrid" if use_cands else "Pure End-to-End"
    if beta > 0:
        mode_str += f" + Bayesian Calibration (beta={beta}, cap={args.bayes_cap})"
    print(f"Adapter: {args.adapter_dir} | Architecture: {mode_str}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(PROJECT_ROOT / "data" / "lexicon_3498.json", "r", encoding="utf-8") as f:
        lex = json.load(f)
    chars_map = lex["chars"]
    vocab_chars = list(chars_map.keys())
    char_to_tid = {ch: rec["qwen_token_id"] for ch, rec in chars_map.items()}
    vocab_tids_list = [char_to_tid[ch] for ch in vocab_chars]
    tid_to_vidx = {tid: i for i, tid in enumerate(vocab_tids_list)}
    vocab_token_ids = torch.tensor(vocab_tids_list, dtype=torch.long, device=device)

    base_path = str(PROJECT_ROOT / "Qwen2.5-0.5B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(base_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        base_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    model = model.merge_and_unload()
    model.to(device)
    model.eval()

    engine = FastStrokeEngine()
    calibrator = (
        OutlierRobustBayesianCalibrator(
            vocab_chars,
            chars_map,
            beta=beta,
            cap=args.bayes_cap,
            pref_pen=args.bayes_pref_pen,
            homo_pen=args.bayes_homo_pen,
        )
        if beta > 0
        else None
    )

    dict_metrics = {}
    dict_path = PROJECT_ROOT / "outputs" / "dict_baseline_metrics.json"
    if dict_path.exists():
        with open(dict_path, "r", encoding="utf-8") as f:
            dict_metrics = json.load(f)

    report = {
        "adapter_dir": args.adapter_dir,
        "use_candidates": use_cands,
        "bayes_beta": beta,
        "splits": {},
        "showcase_cases": [],
    }

    for name, fn in [
        ("val_5k", "val_5k.jsonl"),
        ("val_zero_ctx_2k", "val_zero_ctx_2k.jsonl"),
        ("test_5k", "test_5k.jsonl"),
    ]:
        rows = load_jsonl(PROJECT_ROOT / "data" / fn)
        items = pretokenize_eval(rows, tokenizer, char_to_tid, use_candidates=use_cands)
        t0 = time.time()
        m = evaluate_split(
            model,
            rows,
            items,
            vocab_token_ids,
            tid_to_vidx,
            tokenizer.pad_token_id,
            device,
            engine=engine,
            calibrator=calibrator,
            batch_size=32,
        )
        dt = time.time() - t0
        m["elapsed_sec"] = round(dt, 2)
        if name in dict_metrics:
            m["dict_baseline_top1"] = dict_metrics[name]["top1"]
            m["delta_vs_dict_top1"] = round(m["top1"] - dict_metrics[name]["top1"], 4)
        report["splits"][name] = m

        print(f"\n=== {mode_str} [{name}] ({len(items)} samples, {dt:.1f}s, LLM {m['llm_ms_per_char']} ms/char) ===")
        delta_str = f" (vs Dict: {m['delta_vs_dict_top1']*100:+.2f}%)" if "delta_vs_dict_top1" in m else ""
        print(
            f"  Overall: Top-1={m['top1']*100:.2f}%{delta_str} | Real-EMG(clean+noise)={m['real_emg_top1']*100:.2f}% | "
            f"Top-3={m['top3']*100:.2f}% | Macro={m['macro_acc']*100:.2f}% | ZeroCtx={m['zero_ctx_top1']*100:.2f}%"
        )
        for sc, sm in m["by_scenario"].items():
            print(f"  - {sc:15s} (n={sm['count']:4d}): Top-1={sm['top1']*100:.2f}% | Top-3={sm['top3']*100:.2f}%")

    # Representative case studies (measuring real-time single-query latency!)
    showcase_cases = [
        ("正常识别", "下大", ["横", "竖", "横折钩", "竖", "点", "点", "点", "点"], "雨"),
        ("轻微偏差纠错", "大学", ["撇", "横", "横", "竖", "横"], "生"),
        ("混淆字消歧(输入代)", "安全", ["撇", "竖", "横", "卧钩", "点"], "带"),
        ("信息不足补全", "稀", ["横", "竖", "横"], "土"),
        ("强先验早期预测", "床前明月", ["点", "撇", "竖", "横"], "光"),
        ("连续对话(你好)", "你", ["撇点", "撇", "提", "横撇", "弯钩", "横"], "好"),
    ]
    print("\n=== Representative Case Studies (End-to-End Real-Time Query) ===")
    for cat, ctx, strokes, gold in showcase_cases:
        t_s0 = time.perf_counter()
        full_sc = engine.query_full(strokes, k=15)
        pref_sc = engine.query_prefix(strokes, k=5, exclude=[c for c, _ in full_sc])
        t_s1 = time.perf_counter()
        llm_top3 = predict_single(
            model,
            tokenizer,
            vocab_chars,
            vocab_token_ids,
            ctx,
            strokes,
            device,
            full_scored=full_sc,
            prefix_scored=pref_sc,
            use_candidates=use_cands,
            calibrator=calibrator,
            topk=3,
        )
        t_s2 = time.perf_counter()
        pred_ch = llm_top3[0][0]
        ok = "PASS" if pred_ch == gold else "MISS"
        ms_stroke = (t_s1 - t_s0) * 1000.0
        ms_llm = (t_s2 - t_s1) * 1000.0
        print(
            f"  [{ok}] {cat:14s} | {ctx}[{gold}] | 笔顺:{'、'.join(c for c,_ in full_sc[:3])} | "
            f"前缀:{'、'.join(c for c,_ in pref_sc[:3])} | 预测:{pred_ch} (top3={llm_top3}) | "
            f"{ms_stroke:.1f}+{ms_llm:.1f}={ms_stroke+ms_llm:.1f}ms"
        )
        report["showcase_cases"].append(
            {
                "category": cat,
                "context": ctx,
                "strokes": strokes,
                "target": gold,
                "full_top5": [c for c, _ in full_sc[:5]],
                "prefix_top3": [c for c, _ in pref_sc[:3]],
                "llm_top3": llm_top3,
                "correct": pred_ch == gold,
                "ms_stroke": round(ms_stroke, 2),
                "ms_llm": round(ms_llm, 2),
            }
        )

    out_path = Path(report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nSaved evaluation report to {out_path}")


if __name__ == "__main__":
    main()
