"""Comprehensive 6-dimension evaluation for Qwen2.5-0.5B-Instruct LoRA stroke models
(supports both Pure End-to-End and Dual-Channel Hybrid models automatically via model_meta.json)
with side-by-side comparison against the Dictionary Baseline and representative case studies.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from fast_stroke_engine import FastStrokeEngine
from stroke_utils import PROJECT_ROOT, build_chat_messages
from train_lora import evaluate_fast, load_jsonl, pretokenize_eval


def detect_use_candidates(adapter_dir: str, override: Optional[bool] = None) -> bool:
    if override is not None:
        return override
    meta_path = Path(adapter_dir) / "model_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return bool(meta.get("use_candidates", False))
    return False


@torch.inference_mode()
def predict_single(
    model,
    tokenizer,
    vocab_chars: List[str],
    vocab_token_ids: torch.Tensor,
    left_context: str,
    strokes: List[str],
    device: torch.device,
    full_cands: Optional[List[str]] = None,
    prefix_cands: Optional[List[str]] = None,
    topk: int = 5,
):
    msgs = build_chat_messages(
        left_context,
        strokes,
        target_char=None,
        full_cands=full_cands,
        prefix_cands=prefix_cands,
    )
    prefix = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if not isinstance(prefix, list):
        prefix = prefix["input_ids"]
    inp = torch.tensor([prefix], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.model(input_ids=inp, use_cache=False).last_hidden_state[0, -1]
        logits = model.lm_head(hidden)
        cand = logits.index_select(0, vocab_token_ids)
        probs = torch.softmax(cand.float(), dim=-1)
        vals, idxs = torch.topk(probs, k=topk)
    return [(vocab_chars[int(i)], round(float(v), 4)) for v, i in zip(vals, idxs)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--adapter_dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "qwen05b_lora_hybrid"),
    )
    parser.add_argument(
        "--report_path",
        type=str,
        default=None,
    )
    parser.add_argument("--use_candidates", action="store_true", default=None)
    args = parser.parse_args()

    use_cands = detect_use_candidates(args.adapter_dir, args.use_candidates)
    report_path = args.report_path or str(Path(args.adapter_dir) / "eval_report.json")
    print(f"Adapter: {args.adapter_dir} | Architecture: {'Dual-Channel Hybrid' if use_cands else 'Pure End-to-End'}")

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

    dict_metrics = {}
    dict_path = PROJECT_ROOT / "outputs" / "dict_baseline_metrics.json"
    if dict_path.exists():
        with open(dict_path, "r", encoding="utf-8") as f:
            dict_metrics = json.load(f)

    report = {
        "adapter_dir": args.adapter_dir,
        "use_candidates": use_cands,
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
        m = evaluate_fast(model, items, vocab_token_ids, tid_to_vidx, tokenizer.pad_token_id, device, batch_size=64)
        dt = time.time() - t0
        m["elapsed_sec"] = round(dt, 2)
        m["llm_ms_per_char"] = round(dt / len(items) * 1000.0, 2)
        if name in dict_metrics:
            m["dict_baseline_top1"] = dict_metrics[name]["top1"]
            m["delta_vs_dict_top1"] = round(m["top1"] - dict_metrics[name]["top1"], 4)
        report["splits"][name] = m

        tag = "Hybrid-LoRA" if use_cands else "Pure-LoRA"
        print(f"\n=== Qwen2.5-0.5B-{tag} [{name}] ({len(items)} samples, {dt:.1f}s, LLM {m['llm_ms_per_char']} ms/char) ===")
        delta_str = f" (vs Dict: {m['delta_vs_dict_top1']*100:+.2f}%)" if "delta_vs_dict_top1" in m else ""
        print(
            f"  Overall: Top-1={m['top1']*100:.2f}%{delta_str} | Real-EMG(clean+noise)={m['real_emg_top1']*100:.2f}% | "
            f"Top-3={m['top3']*100:.2f}% | Macro={m['macro_acc']*100:.2f}% | ZeroCtx={m['zero_ctx_top1']*100:.2f}%"
        )
        for sc, sm in m["by_scenario"].items():
            print(f"  - {sc:15s} (n={sm['count']:4d}): Top-1={sm['top1']*100:.2f}% | Top-3={sm['top3']*100:.2f}%")

    # Representative case studies (measuring real-time single-query latency!)
    engine = FastStrokeEngine()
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
        full_c, pref_c = engine.query_both(strokes, k_full=5, k_prefix=3)
        t_s1 = time.perf_counter()
        llm_top3 = predict_single(
            model,
            tokenizer,
            vocab_chars,
            vocab_token_ids,
            ctx,
            strokes,
            device,
            full_cands=full_c if use_cands else None,
            prefix_cands=pref_c if use_cands else None,
            topk=3,
        )
        t_s2 = time.perf_counter()
        pred_ch = llm_top3[0][0]
        ok = "PASS" if pred_ch == gold else "MISS"
        ms_stroke = (t_s1 - t_s0) * 1000.0
        ms_llm = (t_s2 - t_s1) * 1000.0
        print(
            f"  [{ok}] {cat:14s} | {ctx}[{gold}] | 笔顺:{'、'.join(full_c[:3])} | 前缀:{'、'.join(pref_c[:3])} | "
            f"预测:{pred_ch} (top3={llm_top3}) | {ms_stroke:.1f}+{ms_llm:.1f}={ms_stroke+ms_llm:.1f}ms"
        )
        report["showcase_cases"].append(
            {
                "category": cat,
                "context": ctx,
                "strokes": strokes,
                "target": gold,
                "full_top5": full_c,
                "prefix_top3": pref_c,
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
