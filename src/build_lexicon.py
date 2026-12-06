"""Build the ~3,499-character stroke lexicon from the official 《现代汉语常用字表》(3,500 chars)
aligned with 33-class sEMG stroke labels, Qwen2.5-0.5B-Instruct single-token IDs,
offline pinyin homophone groups, and multi-domain Chinese corpus frequencies.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

from transformers import AutoTokenizer

from stroke_utils import (
    PROJECT_ROOT,
    emg_ids_to_llm_strokes,
    gf_strokes_to_emg_ids,
    load_stroke_labels,
)


def load_official_common_chars() -> list[str]:
    path = PROJECT_ROOT / "data" / "common_chars_3500.txt"
    chars = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        for ch in s:
            if "\u4e00" <= ch <= "\u9fff":
                chars.append(ch)
    return list(dict.fromkeys(chars))


def count_corpus_frequencies(valid_set: set[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    # 1. Wiki + THUCNews train + Poetry/Idioms
    for fn in ["wiki_zh.txt", "thucnews_train.txt", "poetry_idioms.txt"]:
        p = PROJECT_ROOT / "data" / "raw_corpora" / fn
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    for ch in line:
                        if ch in valid_set:
                            counts[ch] += 1
    # 2. LCCC train
    lccc_train = PROJECT_ROOT / "data" / "raw_lccc" / "lccc_train_nextchar.jsonl"
    if lccc_train.exists():
        with open(lccc_train, "r", encoding="utf-8") as f:
            for line in f:
                ch = json.loads(line)["target"]
                if ch in valid_set:
                    counts[ch] += 1
    return counts


def main() -> None:
    id_to_stroke, stroke_to_id = load_stroke_labels()

    with open(PROJECT_ROOT / "gf_stroke_cleaned_simple.json", "r", encoding="utf-8") as f:
        gf_list = json.load(f)
    gf_map = {item["char"]: item["name_seq"] for item in gf_list}

    with open(PROJECT_ROOT / "data" / "char_pinyin.json", "r", encoding="utf-8") as f:
        pinyin_map = json.load(f)

    tok = AutoTokenizer.from_pretrained(str(PROJECT_ROOT / "Qwen2.5-0.5B-Instruct"))

    common_3500 = load_official_common_chars()
    print(f"Loaded official common chars: {len(common_3500)}")

    missing_in_gf = [ch for ch in common_3500 if ch not in gf_map]
    multi_tok = [ch for ch in common_3500 if ch in gf_map and len(tok.encode(ch, add_special_tokens=False)) != 1]
    print(f"Missing in GF stroke lexicon: {len(missing_in_gf)} {missing_in_gf}")
    print(f"Multi-token in Qwen2.5:       {len(multi_tok)} {multi_tok}")

    selected = [
        ch for ch in common_3500
        if ch in gf_map and len(tok.encode(ch, add_special_tokens=False)) == 1
    ]
    selected_set = set(selected)
    print(f"Final aligned official common vocab size: {len(selected)} (100% single-token & stroke-mapped)")

    corpus_freq = count_corpus_frequencies(selected_set)
    # Sort descending by multi-domain corpus frequency
    selected.sort(key=lambda c: (-corpus_freq[c], c))
    ge15 = sum(1 for c in selected if corpus_freq[c] >= 15)
    zero_cnt = [c for c in selected if corpus_freq[c] == 0]
    print(f"Multi-domain corpus coverage: >=15 occurrences={ge15}/{len(selected)}, 0 occurrences={len(zero_cnt)} {zero_cnt[:10]}")

    # Build pinyin homophone groups within selected lexicon
    py_groups: dict[str, list[str]] = defaultdict(list)
    for ch in selected:
        py = pinyin_map.get(ch, "")
        if py:
            py_groups[py].append(ch)

    chars_dict = {}
    stroke_seq_to_chars: dict[str, list[str]] = defaultdict(list)
    for ch in selected:
        emg_ids = gf_strokes_to_emg_ids(ch, gf_map[ch], stroke_to_id)
        llm_strokes = emg_ids_to_llm_strokes(emg_ids, id_to_stroke)
        py = pinyin_map.get(ch, "")
        homophones = [h for h in py_groups.get(py, []) if h != ch][:15]
        tid = int(tok.encode(ch, add_special_tokens=False)[0])
        chars_dict[ch] = {
            "emg_ids": emg_ids,
            "llm_strokes": llm_strokes,
            "qwen_token_id": tid,
            "pinyin": py,
            "homophones": homophones,
            "train_freq": int(corpus_freq[ch]),
        }
        stroke_seq_to_chars[" ".join(llm_strokes)].append(ch)

    colliding_groups = {k: v for k, v in stroke_seq_to_chars.items() if len(v) > 1}
    colliding_chars = sum(len(v) for v in colliding_groups.values())

    out_obj = {
        "source": "《现代汉语常用字表》(1988) ∩ gf_stroke_cleaned_simple ∩ Qwen2.5 single-token",
        "vocab_size": len(selected),
        "id_to_stroke": id_to_stroke,
        "colliding_groups_count": len(colliding_groups),
        "colliding_chars_count": colliding_chars,
        "chars": chars_dict,
    }

    out_path = PROJECT_ROOT / "data" / "lexicon_3498.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)

    print(f"Saved {out_path} ({len(selected)} chars)")
    print(f"Stroke-colliding groups: {len(colliding_groups)} ({colliding_chars} chars)")
    print("Sample showcase chars check:")
    for ch in ["永", "好", "雨", "生", "代", "带", "土", "士", "工", "光", "你", "心", "乙", "稀"]:
        if ch in chars_dict:
            rec = chars_dict[ch]
            print(f"  {ch} (freq={rec['train_freq']}, py={rec['pinyin']}): LLM={rec['llm_strokes']}")
        else:
            print(f"  {ch}: NOT IN VOCAB")


if __name__ == "__main__":
    main()
