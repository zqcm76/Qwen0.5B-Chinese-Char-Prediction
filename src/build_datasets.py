"""Build multi-domain train_80k, val_5k, test_5k, val_zero_ctx_2k, and test_sentences_300:
  - Wiki-zh (~40%)         : document/clause-hash split 90/5/5
  - THUCNews (~30%)        : official train / valid / test split
  - LCCC Dialogue (~20%)   : official train / valid / test split
  - Poetry & Idioms (~10%) : line-hash split 90/5/5

Guarantees:
  - Zero document/sentence leakage across train / val / test
  - Stratified floor >= 15 samples for EVERY character in the ~3,500 official common lexicon
  - 33x33 sEMG confusion matrix simulation + 5-scenario noise distribution
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from stroke_utils import (
    PROJECT_ROOT,
    apply_minor_perturbation,
    apply_prefix_truncation,
    emg_ids_to_llm_strokes,
    load_exact_confusion_matrix,
    load_stroke_labels,
    sample_emg_confusion,
)

TRAIN_TOTAL = 80_000
FLOOR_PER_CHAR = 15
VAL_TOTAL = 5_000
TEST_TOTAL = 5_000
ZERO_CTX_TOTAL = 2_000
NUM_CONT_SENTENCES = 300
MAX_CTX_LEN = 24

# Domain sampling proportions
DOMAIN_WEIGHTS = {
    "wiki": 0.40,
    "news": 0.30,
    "lccc": 0.20,
    "poetry_idiom": 0.10,
}


def load_lexicon() -> dict:
    with open(PROJECT_ROOT / "data" / "lexicon_3498.json", "r", encoding="utf-8") as f:
        return json.load(f)


def deterministic_split(line: str) -> str:
    """Hash-split lines strictly into 90% train / 5% valid / 5% test without leakage."""
    h = int(hashlib.md5(line.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 90:
        return "train"
    if h < 95:
        return "valid"
    return "test"


def sample_pairs_from_clauses(
    clauses: List[str],
    vocab_set: set[str],
    rng: np.random.Generator,
    max_pairs: int,
    per_char_ctx: Dict[str, List[str]] | None = None,
    cap_per_char: int = 80,
) -> List[Tuple[str, str]]:
    """Extract (left_context, target) pairs from clean Chinese clauses."""
    pairs: List[Tuple[str, str]] = []
    # Also scan clauses to populate rare-character context bank if requested
    for clause in clauses:
        n = len(clause)
        if n < 2:
            continue
        if per_char_ctx is not None:
            for pos, ch in enumerate(clause):
                if ch not in vocab_set:
                    continue
                lst = per_char_ctx[ch]
                ctx = clause[max(0, pos - MAX_CTX_LEN) : pos]
                if len(lst) < cap_per_char:
                    lst.append(ctx)
                elif rng.random() < cap_per_char / (len(lst) + 1):
                    lst[int(rng.integers(0, cap_per_char))] = ctx
        # Pick 1-2 random positions per clause for the natural pool
        valid_pos = [i for i, ch in enumerate(clause) if ch in vocab_set]
        if not valid_pos:
            continue
        picks = 2 if len(valid_pos) >= 8 else 1
        for pos in rng.choice(valid_pos, size=min(picks, len(valid_pos)), replace=False):
            pos = int(pos)
            ctx = clause[max(0, pos - MAX_CTX_LEN) : pos]
            pairs.append((ctx, clause[pos]))
    if len(pairs) > max_pairs:
        idx = rng.choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[int(i)] for i in idx]
    return pairs


def load_domain_pools(vocab_set: set[str], rng: np.random.Generator):
    """Load split-isolated (context, target) pools + full test sentences across all 4 domains."""
    corp_dir = PROJECT_ROOT / "data" / "raw_corpora"
    lccc_dir = PROJECT_ROOT / "data" / "raw_lccc"

    per_char_ctx: Dict[str, List[str]] = defaultdict(list)
    pools: Dict[str, Dict[str, List[Tuple[str, str]]]] = {
        "train": {},
        "valid": {},
        "test": {},
    }
    test_clauses_by_domain: Dict[str, List[str]] = defaultdict(list)

    # 1. Wiki-zh (hash split 90/5/5)
    wiki_splits: Dict[str, List[str]] = {"train": [], "valid": [], "test": []}
    with open(corp_dir / "wiki_zh.txt", "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                wiki_splits[deterministic_split(s)].append(s)
    pools["train"]["wiki"] = sample_pairs_from_clauses(wiki_splits["train"], vocab_set, rng, 150_000, per_char_ctx)
    pools["valid"]["wiki"] = sample_pairs_from_clauses(wiki_splits["valid"], vocab_set, rng, 20_000)
    pools["test"]["wiki"] = sample_pairs_from_clauses(wiki_splits["test"], vocab_set, rng, 20_000)
    test_clauses_by_domain["wiki"] = [s for s in wiki_splits["test"] if 6 <= len(s) <= 18 and all(c in vocab_set for c in s)]
    print(f"[Pool wiki] train={len(pools['train']['wiki'])}, valid={len(pools['valid']['wiki'])}, test={len(pools['test']['wiki'])}")

    # 2. THUCNews (official split)
    for sp in ("train", "valid", "test"):
        lines = [s.strip() for s in open(corp_dir / f"thucnews_{sp}.txt", "r", encoding="utf-8") if s.strip()]
        pools[sp]["news"] = sample_pairs_from_clauses(
            lines, vocab_set, rng, 120_000 if sp == "train" else 20_000, per_char_ctx if sp == "train" else None
        )
        if sp == "test":
            test_clauses_by_domain["news"] = [s for s in lines if 6 <= len(s) <= 18 and all(c in vocab_set for c in s)]
    print(f"[Pool news] train={len(pools['train']['news'])}, valid={len(pools['valid']['news'])}, test={len(pools['test']['news'])}")

    # 3. Poetry & Idioms (hash split 90/5/5)
    pi_splits: Dict[str, List[str]] = {"train": [], "valid": [], "test": []}
    with open(corp_dir / "poetry_idioms.txt", "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                pi_splits[deterministic_split(s)].append(s)
    pools["train"]["poetry_idiom"] = sample_pairs_from_clauses(pi_splits["train"], vocab_set, rng, 80_000, per_char_ctx)
    pools["valid"]["poetry_idiom"] = sample_pairs_from_clauses(pi_splits["valid"], vocab_set, rng, 10_000)
    pools["test"]["poetry_idiom"] = sample_pairs_from_clauses(pi_splits["test"], vocab_set, rng, 10_000)
    test_clauses_by_domain["poetry_idiom"] = [s for s in pi_splits["test"] if 5 <= len(s) <= 16 and all(c in vocab_set for c in s)]
    print(
        f"[Pool poetry_idiom] train={len(pools['train']['poetry_idiom'])}, "
        f"valid={len(pools['valid']['poetry_idiom'])}, test={len(pools['test']['poetry_idiom'])}"
    )

    # 4. LCCC Dialogue (official split)
    utterances_test: Dict[Tuple[int, int], Dict[int, str]] = defaultdict(dict)
    for sp, stride in (("train", 8), ("valid", 10), ("test", 5)):
        arr: List[Tuple[str, str]] = []
        with open(lccc_dir / f"lccc_{sp}_nextchar.jsonl", "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                o = json.loads(line)
                ch = o["target"]
                if sp == "test":
                    utterances_test[(o["conversation_id"], o["utterance_id"])][o["position"]] = ch
                if ch not in vocab_set:
                    continue
                if sp == "train":
                    lst = per_char_ctx[ch]
                    if len(lst) < 80:
                        lst.append(o["context"][-MAX_CTX_LEN:])
                if idx % stride == 0:
                    arr.append((o["context"][-MAX_CTX_LEN:], ch))
        pools[sp]["lccc"] = arr
    for pos_map in utterances_test.values():
        n = len(pos_map)
        if 5 <= n <= 18 and all(i in pos_map for i in range(n)):
            s = "".join(pos_map[i] for i in range(n))
            if all(ch in vocab_set for ch in s):
                test_clauses_by_domain["lccc"].append(s)
    print(f"[Pool lccc] train={len(pools['train']['lccc'])}, valid={len(pools['valid']['lccc'])}, test={len(pools['test']['lccc'])}")

    return pools, per_char_ctx, test_clauses_by_domain


def synthesize_sample(
    context: str,
    target: str,
    domain: str,
    chars_map: dict,
    all_chars: List[str],
    id_to_stroke: List[str],
    cm_cdf: np.ndarray,
    rng: np.random.Generator,
    mode_probs: Tuple[float, float, float, float, float],
) -> dict:
    ctx = context[-MAX_CTX_LEN:] if context else ""
    rec = chars_map[target]
    gt_emg = rec["emg_ids"]
    gt_llm = rec["llm_strokes"]
    p_emg, p_minor, p_trunc, p_homo, p_ctx = mode_probs

    if len(ctx) == 0:
        if rng.random() < 0.85:
            obs_emg = sample_emg_confusion(gt_emg, cm_cdf, rng)
            obs_llm = emg_ids_to_llm_strokes(obs_emg, id_to_stroke)
            scenario = "clean" if obs_llm == gt_llm else "emg_noise"
        else:
            obs_emg = apply_minor_perturbation(sample_emg_confusion(gt_emg, cm_cdf, rng), rng)
            obs_llm = emg_ids_to_llm_strokes(obs_emg, id_to_stroke)
            scenario = "minor_perturb"
    else:
        r = rng.random()
        if r < p_emg:
            obs_emg = sample_emg_confusion(gt_emg, cm_cdf, rng)
            obs_llm = emg_ids_to_llm_strokes(obs_emg, id_to_stroke)
            scenario = "clean" if obs_llm == gt_llm else "emg_noise"
        elif r < p_emg + p_minor:
            obs_emg = apply_minor_perturbation(sample_emg_confusion(gt_emg, cm_cdf, rng), rng)
            obs_llm = emg_ids_to_llm_strokes(obs_emg, id_to_stroke)
            scenario = "minor_perturb"
        elif r < p_emg + p_minor + p_trunc and len(ctx) >= 2 and len(gt_emg) >= 4:
            obs_emg = sample_emg_confusion(apply_prefix_truncation(gt_emg, rng), cm_cdf, rng)
            obs_llm = emg_ids_to_llm_strokes(obs_emg, id_to_stroke)
            scenario = "prefix_trunc"
        elif r < p_emg + p_minor + p_trunc + p_homo and len(ctx) >= 2 and rec["homophones"]:
            homos = rec["homophones"]
            homo_char = homos[int(rng.integers(0, min(len(homos), 6)))]
            obs_emg = sample_emg_confusion(chars_map[homo_char]["emg_ids"], cm_cdf, rng)
            obs_llm = emg_ids_to_llm_strokes(obs_emg, id_to_stroke)
            scenario = "homophone_typo"
        elif p_ctx > 0 and len(ctx) >= 4:
            pos = int(rng.integers(0, len(ctx) - 1))
            rand_ch = all_chars[int(rng.integers(0, min(len(all_chars), 1000)))]
            ctx = ctx[:pos] + rand_ch + ctx[pos + 1 :]
            obs_emg = sample_emg_confusion(gt_emg, cm_cdf, rng)
            obs_llm = emg_ids_to_llm_strokes(obs_emg, id_to_stroke)
            scenario = "ctx_robust"
        else:
            obs_emg = sample_emg_confusion(gt_emg, cm_cdf, rng)
            obs_llm = emg_ids_to_llm_strokes(obs_emg, id_to_stroke)
            scenario = "clean" if obs_llm == gt_llm else "emg_noise"

    return {
        "context": ctx,
        "strokes": obs_llm,
        "emg_ids": obs_emg,
        "target": target,
        "scenario": scenario,
        "domain": domain,
        "ctx_len": len(ctx),
    }


def maybe_trim_context(ctx: str, rng: np.random.Generator) -> str:
    if not ctx:
        return ""
    n = len(ctx)
    r = rng.random()
    if r < 0.08:
        return ""
    if n > 3 and r < 0.35:
        return ctx[-int(rng.integers(1, 4)) :]
    return ctx[-MAX_CTX_LEN:]


def sample_mixed_domain_pairs(
    domain_pools: Dict[str, List[Tuple[str, str]]],
    total: int,
    rng: np.random.Generator,
) -> List[Tuple[str, str, str]]:
    out: List[Tuple[str, str, str]] = []
    domains = list(DOMAIN_WEIGHTS.keys())
    counts = [int(round(total * DOMAIN_WEIGHTS[d])) for d in domains]
    counts[0] += total - sum(counts)
    for dom, cnt in zip(domains, counts):
        pool = domain_pools[dom]
        replace = len(pool) < cnt
        idxs = rng.choice(len(pool), size=cnt, replace=replace)
        for i in idxs:
            ctx, ch = pool[int(i)]
            out.append((ctx, ch, dom))
    rng.shuffle(out)
    return out


def write_jsonl(path: Path, rows: List[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def summarize(name: str, rows: List[dict]) -> None:
    sc = Counter(r["scenario"] for r in rows)
    dom = Counter(r["domain"] for r in rows)
    targets = set(r["target"] for r in rows)
    zero_ctx = sum(1 for r in rows if r["ctx_len"] == 0)
    print(
        f"[{name}] total={len(rows)}, unique_chars={len(targets)}, "
        f"zero_ctx={zero_ctx} ({zero_ctx/len(rows)*100:.1f}%)\n"
        f"  scenarios={dict(sc)}\n  domains={dict(dom)}"
    )


def main() -> None:
    rng = np.random.default_rng(20261206)
    lex = load_lexicon()
    chars_map = lex["chars"]
    all_chars = list(chars_map.keys())
    vocab_set = set(all_chars)
    id_to_stroke, _ = load_stroke_labels()
    cm = load_exact_confusion_matrix()
    cm_cdf = np.cumsum(cm, axis=1)
    cm_cdf[:, -1] = 1.0

    pools, per_char_ctx, test_clauses_by_domain = load_domain_pools(vocab_set, rng)

    # 1. Build train_80k.jsonl (stratified floor across all ~3,500 chars + multi-domain natural mix)
    train_probs = (0.70, 0.15, 0.07, 0.05, 0.03)
    train_rows: List[dict] = []

    for ch in all_chars:
        ctxs = per_char_ctx.get(ch, [])
        n_zero = 3 if len(ctxs) < 12 else 2
        for _ in range(n_zero):
            train_rows.append(
                synthesize_sample("", ch, "floor_zero", chars_map, all_chars, id_to_stroke, cm_cdf, rng, train_probs)
            )
        n_rem = FLOOR_PER_CHAR - n_zero
        if ctxs:
            for ci in rng.integers(0, len(ctxs), size=n_rem):
                ctx = maybe_trim_context(ctxs[int(ci)], rng)
                train_rows.append(
                    synthesize_sample(ctx, ch, "floor_multi", chars_map, all_chars, id_to_stroke, cm_cdf, rng, train_probs)
                )
        else:
            for _ in range(n_rem):
                train_rows.append(
                    synthesize_sample("", ch, "floor_zero", chars_map, all_chars, id_to_stroke, cm_cdf, rng, train_probs)
                )

    n_nat = TRAIN_TOTAL - len(train_rows)
    for ctx, ch, dom in sample_mixed_domain_pairs(pools["train"], n_nat, rng):
        ctx = maybe_trim_context(ctx, rng)
        train_rows.append(
            synthesize_sample(ctx, ch, dom, chars_map, all_chars, id_to_stroke, cm_cdf, rng, train_probs)
        )

    rng.shuffle(train_rows)
    write_jsonl(PROJECT_ROOT / "data" / "train_80k.jsonl", train_rows)
    summarize("train_80k", train_rows)

    # 2. Build val_5k.jsonl & test_5k.jsonl (strictly from split-isolated multi-domain pools)
    eval_probs = (0.80, 0.10, 0.05, 0.05, 0.00)
    for sp, total, out_fn in (("valid", VAL_TOTAL, "val_5k.jsonl"), ("test", TEST_TOTAL, "test_5k.jsonl")):
        rows = []
        for ctx, ch, dom in sample_mixed_domain_pairs(pools[sp], total, rng):
            rows.append(
                synthesize_sample(ctx, ch, dom, chars_map, all_chars, id_to_stroke, cm_cdf, rng, eval_probs)
            )
        write_jsonl(PROJECT_ROOT / "data" / out_fn, rows)
        summarize(out_fn.replace(".jsonl", ""), rows)

    # 3. Build val_zero_ctx_2k.jsonl (stratified head/mid/tail diagnostic set)
    n_v = len(all_chars)
    chosen_chars = (
        list(rng.choice(all_chars[:500], size=500, replace=False))
        + list(rng.choice(all_chars[500:2000], size=750, replace=False))
        + list(rng.choice(all_chars[2000:n_v], size=min(750, n_v - 2000), replace=False))
    )
    zero_rows = []
    for ch in chosen_chars:
        gt_emg = chars_map[ch]["emg_ids"]
        gt_llm = chars_map[ch]["llm_strokes"]
        obs_emg = sample_emg_confusion(gt_emg, cm_cdf, rng)
        obs_llm = emg_ids_to_llm_strokes(obs_emg, id_to_stroke)
        zero_rows.append(
            {
                "context": "",
                "strokes": obs_llm,
                "emg_ids": obs_emg,
                "target": ch,
                "scenario": "clean" if obs_llm == gt_llm else "emg_noise",
                "domain": "zero_ctx_diag",
                "ctx_len": 0,
            }
        )
    write_jsonl(PROJECT_ROOT / "data" / "val_zero_ctx_2k.jsonl", zero_rows)
    summarize("val_zero_ctx_2k", zero_rows)

    # 4. Build test_sentences_300.jsonl (multi-domain held-out full utterances/clauses)
    sent_rows = []
    for dom, weight in DOMAIN_WEIGHTS.items():
        cand = test_clauses_by_domain[dom]
        k = int(round(NUM_CONT_SENTENCES * weight))
        idxs = rng.choice(len(cand), size=min(k, len(cand)), replace=False)
        for si in idxs:
            s = cand[int(si)]
            char_strokes = []
            char_emg_ids = []
            for ch in s:
                obs_emg = sample_emg_confusion(chars_map[ch]["emg_ids"], cm_cdf, rng)
                char_emg_ids.append(obs_emg)
                char_strokes.append(emg_ids_to_llm_strokes(obs_emg, id_to_stroke))
            sent_rows.append(
                {
                    "text": s,
                    "domain": dom,
                    "length": len(s),
                    "char_strokes": char_strokes,
                    "char_emg_ids": char_emg_ids,
                }
            )
    rng.shuffle(sent_rows)
    write_jsonl(PROJECT_ROOT / "data" / "test_sentences_300.jsonl", sent_rows)
    total_chars = sum(r["length"] for r in sent_rows)
    dom_cnt = Counter(r["domain"] for r in sent_rows)
    print(f"[test_sentences_300] sentences={len(sent_rows)}, total_chars={total_chars}, avg_len={total_chars/len(sent_rows):.2f}, domains={dict(dom_cnt)}")


if __name__ == "__main__":
    main()
