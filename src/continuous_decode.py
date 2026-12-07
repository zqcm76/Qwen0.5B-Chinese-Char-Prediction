"""Continuous autoregressive multi-character decoding for real-time interactive writing.

Supports Pure End-to-End, Dual-Channel Hybrid, and Outlier-Robust Bayesian Calibrated
Hybrid decoding (auto-detected via model_meta.json). Compares Greedy (Beam=1) vs
Character-Level Beam Search (Beam=3, 5) on 300 full multi-domain sentences under
33x33 sEMG confusion matrix simulation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from bayesian_calibrator import OutlierRobustBayesianCalibrator
from evaluate import detect_use_candidates
from fast_stroke_engine import FastStrokeEngine
from stroke_utils import PROJECT_ROOT, build_chat_messages


class ContinuousStrokeDecoder:
    def __init__(
        self,
        adapter_dir: str,
        device: torch.device,
        use_candidates: Optional[bool] = None,
        bayes_beta: Optional[float] = None,
        bayes_cap: float = 7.0,
        bayes_pref_pen: float = 3.5,
        bayes_homo_pen: float = 4.2,
    ) -> None:
        self.device = device
        self.use_candidates = detect_use_candidates(adapter_dir, use_candidates)
        self.bayes_beta = bayes_beta if bayes_beta is not None else (0.5 if self.use_candidates else 0.0)
        self.engine = FastStrokeEngine() if (self.use_candidates or self.bayes_beta > 0.0) else None

        with open(PROJECT_ROOT / "data" / "lexicon_3498.json", "r", encoding="utf-8") as f:
            lex = json.load(f)
        chars_map = lex["chars"]
        self.vocab_chars = list(chars_map.keys())
        vocab_tids = [chars_map[ch]["qwen_token_id"] for ch in self.vocab_chars]
        self.vocab_token_ids = torch.tensor(vocab_tids, dtype=torch.long, device=device)

        self.calibrator = (
            OutlierRobustBayesianCalibrator(
                self.vocab_chars,
                chars_map,
                beta=self.bayes_beta,
                cap=bayes_cap,
                pref_pen=bayes_pref_pen,
                homo_pen=bayes_homo_pen,
            )
            if self.bayes_beta > 0.0
            else None
        )

        base_path = str(PROJECT_ROOT / "Qwen2.5-0.5B-Instruct")
        self.tokenizer = AutoTokenizer.from_pretrained(base_path)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        base_model = AutoModelForCausalLM.from_pretrained(
            base_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        model = PeftModel.from_pretrained(base_model, adapter_dir)
        self.model = model.merge_and_unload().to(device)
        self.model.eval()

    @torch.inference_mode()
    def batch_topk_logprobs(
        self,
        contexts: Sequence[str],
        strokes: Sequence[str],
        k: int = 5,
        full_cands: Optional[Sequence[str]] = None,
        prefix_cands: Optional[Sequence[str]] = None,
        full_scored: Optional[Sequence[Tuple[str, float]]] = None,
        prefix_scored: Optional[Sequence[Tuple[str, float]]] = None,
    ) -> List[List[Tuple[str, float]]]:
        """Compute calibrated Top-K (char, log_prob) for a batch of left contexts."""
        if full_cands is None and full_scored is not None and self.use_candidates:
            full_cands = [c for c, _ in full_scored[:5]]
        if prefix_cands is None and prefix_scored is not None and self.use_candidates:
            prefix_cands = [c for c, _ in prefix_scored[:3]]

        prefixes: List[List[int]] = []
        for ctx in contexts:
            msgs = build_chat_messages(
                ctx[-24:],
                strokes,
                target_char=None,
                full_cands=full_cands if self.use_candidates else None,
                prefix_cands=prefix_cands if self.use_candidates else None,
            )
            p = self.tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
            if not isinstance(p, list):
                p = p["input_ids"]
            prefixes.append(p)

        bsz = len(prefixes)
        max_len = max(len(p) for p in prefixes)
        pad_id = self.tokenizer.pad_token_id
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=self.device)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
        last_pos = torch.zeros(bsz, dtype=torch.long, device=self.device)
        for i, p in enumerate(prefixes):
            n = len(p)
            input_ids[i, :n] = torch.tensor(p, dtype=torch.long, device=self.device)
            attention_mask[i, :n] = 1
            last_pos[i] = n - 1

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            last_hidden = hidden[torch.arange(bsz, device=self.device), last_pos]
            cand = self.model.lm_head(last_hidden).index_select(1, self.vocab_token_ids).float()
            log_probs = torch.log_softmax(cand, dim=-1)

        if self.calibrator is not None and full_scored is not None:
            ctx_len = max((len(c) for c in contexts), default=0)
            log_probs = self.calibrator.calibrate_log_probs(log_probs, full_scored, prefix_scored or [], ctx_len)

        vals, idxs = torch.topk(log_probs, k=k, dim=-1)
        out: List[List[Tuple[str, float]]] = []
        for i in range(bsz):
            out.append([(self.vocab_chars[int(idx)], float(val)) for val, idx in zip(vals[i], idxs[i])])
        return out

    def decode_sentence(self, char_strokes: Sequence[Sequence[str]], beam_size: int = 1) -> Tuple[str, float, float]:
        """Decode a full continuous stroke-sequence sentence. Returns (text, stroke_sec, llm_sec)."""
        beams: List[Tuple[float, str]] = [(0.0, "")]
        stroke_sec = 0.0
        llm_sec = 0.0

        for strokes in char_strokes:
            full_sc = None
            pref_sc = None
            if self.engine is not None:
                t0 = time.perf_counter()
                full_sc = self.engine.query_full(strokes, k=15)
                pref_sc = self.engine.query_prefix(strokes, k=5, exclude=[c for c, _ in full_sc])
                stroke_sec += time.perf_counter() - t0

            t1 = time.perf_counter()
            ctxs = [b[1] for b in beams]
            topk_list = self.batch_topk_logprobs(
                ctxs, strokes, k=max(beam_size, 1), full_scored=full_sc, prefix_scored=pref_sc
            )
            llm_sec += time.perf_counter() - t1

            next_beams: List[Tuple[float, str]] = []
            for (score, prefix), cands in zip(beams, topk_list):
                for ch, lp in cands:
                    next_beams.append((score + lp, prefix + ch))
            next_beams.sort(key=lambda x: -x[0])
            beams = next_beams[:beam_size]
        return beams[0][1], stroke_sec, llm_sec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--adapter_dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "qwen05b_lora_hybrid"),
    )
    parser.add_argument(
        "--sentences_path",
        type=str,
        default=str(PROJECT_ROOT / "data" / "test_sentences_300.jsonl"),
    )
    parser.add_argument("--beams", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--bayes_beta", type=float, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decoder = ContinuousStrokeDecoder(args.adapter_dir, device, bayes_beta=args.bayes_beta)
    mode = "Dual-Channel Hybrid" if decoder.use_candidates else "Pure End-to-End"
    if decoder.bayes_beta > 0:
        mode += f" + Bayesian Calibration (beta={decoder.bayes_beta})"
    print(f"Adapter: {args.adapter_dir} | Mode: {mode}")

    sents = [json.loads(line) for line in open(args.sentences_path, "r", encoding="utf-8")]

    results = {}
    for B in args.beams:
        t0 = time.time()
        total_chars = 0
        correct_chars = 0
        exact_sents = 0
        first_char_correct = 0
        total_stroke_sec = 0.0
        total_llm_sec = 0.0
        samples_preview = []

        for idx, row in enumerate(sents):
            gold = row["text"]
            pred, s_sec, l_sec = decoder.decode_sentence(row["char_strokes"], beam_size=B)
            total_stroke_sec += s_sec
            total_llm_sec += l_sec
            total_chars += len(gold)
            correct_chars += sum(1 for a, b in zip(gold, pred) if a == b)
            if pred == gold:
                exact_sents += 1
            if pred and pred[0] == gold[0]:
                first_char_correct += 1
            if idx < 8 or (pred != gold and len(samples_preview) < 12):
                samples_preview.append({"gold": gold, "pred": pred, "exact": pred == gold})

        dt = time.time() - t0
        char_acc = correct_chars / max(total_chars, 1)
        sent_acc = exact_sents / max(len(sents), 1)
        first_acc = first_char_correct / max(len(sents), 1)
        ms_stroke = total_stroke_sec / max(total_chars, 1) * 1000.0
        ms_llm = total_llm_sec / max(total_chars, 1) * 1000.0
        ms_total = dt / max(total_chars, 1) * 1000.0

        results[f"beam_{B}"] = {
            "beam_size": B,
            "use_candidates": decoder.use_candidates,
            "bayes_beta": decoder.bayes_beta,
            "sentences": len(sents),
            "total_chars": total_chars,
            "char_acc": round(char_acc, 4),
            "cer": round(1.0 - char_acc, 4),
            "exact_sentence_acc": round(sent_acc, 4),
            "first_char_acc": round(first_acc, 4),
            "ms_stroke_per_char": round(ms_stroke, 2),
            "ms_llm_per_char": round(ms_llm, 2),
            "ms_total_per_char": round(ms_total, 2),
            "elapsed_sec": round(dt, 2),
            "preview": samples_preview[:10],
        }
        print(
            f"[Continuous Beam={B}] CharAcc={char_acc*100:.2f}% (CER={(1-char_acc)*100:.2f}%) | "
            f"ExactSent={sent_acc*100:.2f}% | FirstChar={first_acc*100:.2f}% | "
            f"Latency: {ms_stroke:.1f}ms(stroke)+{ms_llm:.1f}ms(LLM)={ms_total:.1f}ms/char ({dt:.1f}s)"
        )

    suffix = f"_bayes{decoder.bayes_beta:.1f}" if decoder.bayes_beta > 0 else ""
    out_path = Path(args.adapter_dir) / f"continuous_eval_report{suffix}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved continuous evaluation report to {out_path}")


if __name__ == "__main__":
    main()
