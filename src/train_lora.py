"""Clean, fast PyTorch + PEFT LoRA fine-tuning of Qwen2.5-0.5B-Instruct
for stroke-to-Chinese-character prediction with contextual correction.

Key features:
- Strictly computes loss ONLY on target Hanzi token + <|im_end|>
- LoRA r=32, alpha=64 on all linear layers (q/k/v/o/gate/up/down_proj)
- Native Ampere bf16 + SDPA attention + dynamic padding for fast RTX 3060 training
- Fast single-forward-pass 3,498-vocab logit-masked evaluation every epoch
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from stroke_utils import PROJECT_ROOT, build_chat_messages


def load_jsonl(path: Path, limit: int | None = None) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            rows.append(json.loads(line))
    return rows


def pretokenize_train(rows: List[dict], tokenizer, char_to_tid: Dict[str, int]) -> List[Tuple[List[int], List[int]]]:
    eos_id = tokenizer.eos_token_id
    items: List[Tuple[List[int], List[int]]] = []
    for r in rows:
        msgs = build_chat_messages(r["context"], r["strokes"], target_char=None)
        prefix = tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
        )
        # transformers v5 may return BatchEncoding or list[int]
        if not isinstance(prefix, list):
            prefix = prefix["input_ids"]
        tid = char_to_tid[r["target"]]
        input_ids = prefix + [tid, eos_id]
        labels = [-100] * len(prefix) + [tid, eos_id]
        items.append((input_ids, labels))
    return items


def pretokenize_eval(rows: List[dict], tokenizer, char_to_tid: Dict[str, int]) -> List[Tuple[List[int], int, str, int]]:
    items: List[Tuple[List[int], int, str, int]] = []
    for r in rows:
        msgs = build_chat_messages(r["context"], r["strokes"], target_char=None)
        prefix = tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
        )
        if not isinstance(prefix, list):
            prefix = prefix["input_ids"]
        tid = char_to_tid[r["target"]]
        items.append((prefix, tid, r["scenario"], r["ctx_len"]))
    return items


class StrokeTrainDataset(Dataset):
    def __init__(self, items: List[Tuple[List[int], List[int]]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


class LengthBucketBatchSampler(Sampler[List[int]]):
    """Shuffle samples into mega-batches, sort by length within each mega-batch,
    then yield shuffled mini-batches. Eliminates padding waste without hurting SGD randomness.
    """

    def __init__(self, lengths: List[int], batch_size: int, mega_mult: int = 50, seed: int = 42) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.mega_size = batch_size * mega_mult
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        indices = rng.permutation(len(self.lengths))
        batches: List[List[int]] = []
        for start in range(0, len(indices), self.mega_size):
            mega = indices[start : start + self.mega_size].tolist()
            mega.sort(key=lambda i: self.lengths[i])
            for bstart in range(0, len(mega), self.batch_size):
                batches.append(mega[bstart : bstart + self.batch_size])
        rng.shuffle(batches)
        for b in batches:
            yield b


def make_train_collator(pad_id: int):
    def collate(batch):
        max_len = max(len(x[0]) for x in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        for i, (ids, labs) in enumerate(batch):
            n = len(ids)
            input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :n] = 1
            labels[i, :n] = torch.tensor(labs, dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return collate


def unwrap_causal_lm(model):
    """Return underlying CausalLM (with .model and .lm_head) for both PeftModel and merged PreTrainedModel."""
    if hasattr(model, "get_base_model"):
        return model.get_base_model()
    return model


def forward_active_loss(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute exact assistant-only causal LM loss without materializing [B, T, 151936] logits.

    Runs the LoRA-adapted transformer backbone, gathers ONLY the hidden states at
    positions where shift_labels != -100 (2 tokens per sample), then projects via lm_head.
    Cuts lm_head VRAM by >100x on Qwen2.5's 151k vocabulary while producing identical loss/grads.
    """
    inner = unwrap_causal_lm(model)
    backbone_out = inner.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden = backbone_out.last_hidden_state  # [B, T, H]

    shift_hidden = hidden[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    mask = shift_labels != -100
    active_hidden = shift_hidden[mask]  # [N_active, H]
    active_labels = shift_labels[mask]  # [N_active]

    logits = inner.lm_head(active_hidden).float()  # [N_active, V]
    return F.cross_entropy(logits, active_labels)


@torch.inference_mode()
def evaluate_fast(
    model,
    eval_items: List[Tuple[List[int], int, str, int]],
    vocab_token_ids: torch.Tensor,
    tid_to_vidx: Dict[int, int],
    pad_id: int,
    device: torch.device,
    batch_size: int = 64,
) -> dict:
    model.eval()
    inner = unwrap_causal_lm(model)
    total = len(eval_items)
    top1 = 0
    top3 = 0
    zero_total = 0
    zero_top1 = 0
    by_sc = defaultdict(lambda: [0, 0, 0])  # n, top1, top3
    per_char = defaultdict(lambda: [0, 0])  # n, top1

    # Process in batches with right-padding and project lm_head ONLY on last_pos
    for start in range(0, total, batch_size):
        chunk = eval_items[start : start + batch_size]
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

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden = inner.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            last_hidden = hidden[torch.arange(bsz, device=device), last_pos]  # [B, H]
            last_logits = inner.lm_head(last_hidden)  # [B, V]
            cand_logits = last_logits.index_select(1, vocab_token_ids)  # [B, 3499]
            top3_vidx = torch.topk(cand_logits, k=3, dim=-1).indices.cpu().tolist()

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

    macro_acc = float(np.mean([v[1] / v[0] for v in per_char.values()])) if per_char else 0.0
    return {
        "total": total,
        "top1": round(top1 / max(total, 1), 4),
        "top3": round(top3 / max(total, 1), 4),
        "macro_acc": round(macro_acc, 4),
        "zero_ctx_total": zero_total,
        "zero_ctx_top1": round(zero_top1 / max(zero_total, 1), 4) if zero_total else 0.0,
        "by_scenario": {
            sc: {
                "count": v[0],
                "top1": round(v[1] / v[0], 4),
                "top3": round(v[2] / v[0], 4),
            }
            for sc, v in sorted(by_sc.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--grad_ckpt", action="store_true", help="Enable gradient checkpointing for ultra-low VRAM")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=str(PROJECT_ROOT / "outputs" / "qwen05b_lora_stroke"))
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load lexicon & vocab token IDs
    with open(PROJECT_ROOT / "data" / "lexicon_3498.json", "r", encoding="utf-8") as f:
        lex = json.load(f)
    chars_map = lex["chars"]
    vocab_chars = list(chars_map.keys())
    char_to_tid = {ch: rec["qwen_token_id"] for ch, rec in chars_map.items()}
    vocab_tids_list = [char_to_tid[ch] for ch in vocab_chars]
    tid_to_vidx = {tid: i for i, tid in enumerate(vocab_tids_list)}
    vocab_token_ids = torch.tensor(vocab_tids_list, dtype=torch.long, device=device)

    model_path = str(PROJECT_ROOT / "Qwen2.5-0.5B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load & pre-tokenize datasets
    t0 = time.time()
    train_rows = load_jsonl(PROJECT_ROOT / "data" / "train_80k.jsonl", limit=args.max_train_samples)
    val_rows = load_jsonl(PROJECT_ROOT / "data" / "val_5k.jsonl")
    val_zero_rows = load_jsonl(PROJECT_ROOT / "data" / "val_zero_ctx_2k.jsonl")

    train_items = pretokenize_train(train_rows, tokenizer, char_to_tid)
    val_items = pretokenize_eval(val_rows, tokenizer, char_to_tid)
    val_zero_items = pretokenize_eval(val_zero_rows, tokenizer, char_to_tid)
    max_seq = max(len(x[0]) for x in train_items)
    avg_seq = sum(len(x[0]) for x in train_items) / len(train_items)
    print(
        f"Pre-tokenized train={len(train_items)} (avg_len={avg_seq:.1f}, max_len={max_seq}), "
        f"val={len(val_items)}, val_zero={len(val_zero_items)} in {time.time()-t0:.1f}s",
        flush=True,
    )

    # Load Qwen2.5-0.5B-Instruct + LoRA
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    base_model.config.use_cache = False
    if args.grad_ckpt:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.to(device)
    model.print_trainable_parameters()

    batch_sampler = LengthBucketBatchSampler(
        [len(x[0]) for x in train_items],
        batch_size=args.batch_size,
        seed=args.seed,
    )
    loader = DataLoader(
        StrokeTrainDataset(train_items),
        batch_sampler=batch_sampler,
        collate_fn=make_train_collator(tokenizer.pad_token_id),
        num_workers=0,
        pin_memory=True,
    )

    steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(10, int(0.03 * total_steps))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
        betas=(0.9, 0.999),
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(
        f"Training config: epochs={args.epochs}, micro_bs={args.batch_size}, "
        f"grad_accum={args.grad_accum}, eff_bs={args.batch_size*args.grad_accum}, "
        f"steps/ep={steps_per_epoch}, total_steps={total_steps}, warmup={warmup_steps}, lr={args.lr}",
        flush=True,
    )

    history = []
    best_val_top1 = -1.0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        running_loss = 0.0
        log_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = forward_active_loss(model, input_ids, attention_mask, labels) / args.grad_accum

            loss.backward()
            running_loss += loss.item() * args.grad_accum

            if step_idx % args.grad_accum == 0 or step_idx == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                log_steps += 1

                if global_step % 250 == 0:
                    avg_loss = running_loss / max(log_steps * args.grad_accum, 1)
                    cur_lr = scheduler.get_last_lr()[0]
                    elapsed = time.time() - ep_t0
                    print(
                        f"  [Ep {epoch}/{args.epochs} | Step {global_step}/{total_steps}] "
                        f"loss={avg_loss:.4f}, lr={cur_lr:.2e}, elapsed={elapsed:.0f}s",
                        flush=True,
                    )
                    running_loss = 0.0
                    log_steps = 0

        ep_train_sec = time.time() - ep_t0

        # Evaluate on val_5k and val_zero_ctx_2k
        ev_t0 = time.time()
        val_metrics = evaluate_fast(model, val_items, vocab_token_ids, tid_to_vidx, tokenizer.pad_token_id, device)
        zero_metrics = evaluate_fast(model, val_zero_items, vocab_token_ids, tid_to_vidx, tokenizer.pad_token_id, device)
        ev_sec = time.time() - ev_t0

        print(
            f"\n>>> Epoch {epoch}/{args.epochs} Done ({ep_train_sec:.0f}s train + {ev_sec:.1f}s eval)\n"
            f"    val_5k:          Top-1={val_metrics['top1']*100:.2f}% | Top-3={val_metrics['top3']*100:.2f}% | "
            f"Macro={val_metrics['macro_acc']*100:.2f}% | ZeroCtx={val_metrics['zero_ctx_top1']*100:.2f}%\n"
            f"    val_zero_ctx_2k: Top-1={zero_metrics['top1']*100:.2f}% | Top-3={zero_metrics['top3']*100:.2f}%\n"
            f"    val_5k scenarios: "
            + " | ".join(f"{k}:{v['top1']*100:.1f}%" for k, v in val_metrics["by_scenario"].items()),
            flush=True,
        )

        rec = {
            "epoch": epoch,
            "global_step": global_step,
            "train_sec": round(ep_train_sec, 1),
            "val_5k": val_metrics,
            "val_zero_ctx_2k": zero_metrics,
        }
        history.append(rec)

        if val_metrics["top1"] > best_val_top1:
            best_val_top1 = val_metrics["top1"]
            model.save_pretrained(str(out_dir))
            tokenizer.save_pretrained(str(out_dir))
            print(f"    [*] New best model saved to {out_dir} (val_5k Top-1={best_val_top1*100:.2f}%)\n", flush=True)

        with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "history": history, "best_val_top1": best_val_top1}, f, ensure_ascii=False, indent=2)

    print(f"Training complete! Best val_5k Top-1 = {best_val_top1*100:.2f}%")


if __name__ == "__main__":
    main()
