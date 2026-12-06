"""Download official 3,500 Common Chinese Characters list and multi-domain
open-source Chinese corpora:
  1. Official 《现代汉语常用字表》(3,500 chars) -> data/common_chars_3500.txt
  2. Chinese Wikipedia (pleisto/wikipedia-cn-20230720-filtered, streamed ~65MB slice)
  3. THUCNews modern Chinese news (seamew/THUCNewsText train/valid/test arrow files)
  4. Chinese Idioms (pwxcoo/chinese-xinhua idiom.json) & Tang 300 Poems (chinese-poetry)
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import List

from datasets import Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CORP_DIR = DATA_DIR / "raw_corpora"

HF_MIRRORS = ["https://hf-mirror.com", "https://huggingface.co"]

URLS = {
    "common_chars_1988": (
        "https://raw.githubusercontent.com/zispace/hanzi-chars/main/data-charlist/"
        + urllib.parse.quote("《现代汉语常用字表》（1988年）.txt")
    ),
    "idiom_json": "https://raw.githubusercontent.com/pwxcoo/chinese-xinhua/master/data/idiom.json",
    "tang300_json": (
        "https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master/"
        + urllib.parse.quote("全唐诗/唐诗三百首.json")
    ),
}

_SENT_SPLIT_RE = re.compile(r"[。！？!?；;\n\r]+")


def download_file(url: str, dst: Path, timeout: int = 120) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dst, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def download_hf_file(repo_id: str, filename: str, dst: Path) -> None:
    last_err = None
    for base in HF_MIRRORS:
        url = f"{base}/datasets/{repo_id}/resolve/main/{filename}"
        try:
            print(f"  Downloading {url} ...", flush=True)
            download_file(url, dst)
            return
        except Exception as e:
            last_err = e
            print(f"  Mirror {base} failed: {e}", flush=True)
    raise RuntimeError(f"All mirrors failed for {repo_id}/{filename}: {last_err}")


def extract_clean_clauses(text: str, min_len: int = 5, max_len: int = 80) -> List[str]:
    clauses: List[str] = []
    for seg in _SENT_SPLIT_RE.split(text):
        seg = seg.strip()
        if not seg:
            continue
        for sub in re.split(r"[^\u4e00-\u9fff]+", seg):
            if min_len <= len(sub) <= max_len:
                clauses.append(sub)
    return clauses


def fetch_common_chars() -> None:
    dst = DATA_DIR / "common_chars_3500.txt"
    if not dst.exists():
        print("Downloading 《现代汉语常用字表》(1988)...")
        download_file(URLS["common_chars_1988"], dst)
    chars = []
    for line in dst.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        for ch in s:
            if "\u4e00" <= ch <= "\u9fff":
                chars.append(ch)
    unique_chars = list(dict.fromkeys(chars))
    print(f"[common_chars_3500] Verified {dst} ({len(unique_chars)} unique official Hanzi)")


def fetch_poetry_and_idioms() -> None:
    CORP_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CORP_DIR / "poetry_idioms.txt"
    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        print(f"[poetry_idioms] Already exists: {out_path}")
        return

    idiom_path = CORP_DIR / "idiom.json"
    tang_path = CORP_DIR / "tang300.json"
    if not idiom_path.exists():
        download_file(URLS["idiom_json"], idiom_path)
    if not tang_path.exists():
        download_file(URLS["tang300_json"], tang_path)

    out_lines: List[str] = []
    idioms = json.loads(idiom_path.read_text(encoding="utf-8"))
    for item in idioms:
        word = item.get("word", "").strip()
        if len(word) >= 4 and all("\u4e00" <= c <= "\u9fff" for c in word):
            out_lines.append(word)
        ex = item.get("example", "") or ""
        if ex and ex != "无":
            out_lines.extend(extract_clean_clauses(ex, min_len=5, max_len=60))

    tang = json.loads(tang_path.read_text(encoding="utf-8"))
    for poem in tang:
        paras = poem.get("paragraphs", [])
        for p in paras:
            joined = "".join(c for c in p if "\u4e00" <= c <= "\u9fff")
            if len(joined) >= 5:
                out_lines.append(joined)
        for i in range(0, len(paras) - 1, 2):
            c2 = "".join(c for c in (paras[i] + paras[i + 1]) if "\u4e00" <= c <= "\u9fff")
            if 8 <= len(c2) <= 48:
                out_lines.append(c2)

    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"[poetry_idioms] Saved {out_path} ({len(out_lines)} clauses)")


def fetch_wiki_zh(max_bytes: int = 80_000_000) -> None:
    """Stream the first ~80MB (~35k+ articles) of wikipedia-cn-20230720-filtered.json directly over HTTP."""
    out_path = CORP_DIR / "wiki_zh.txt"
    if out_path.exists() and out_path.stat().st_size > 15_000_000:
        print(f"[wiki_zh] Already exists: {out_path}")
        return

    print(f"Streaming ~{max_bytes//1_000_000}MB slice of pleisto/wikipedia-cn-20230720-filtered...", flush=True)
    raw_chunks: List[bytes] = []
    got = 0
    last_err = None
    for base in HF_MIRRORS:
        url = f"{base}/datasets/pleisto/wikipedia-cn-20230720-filtered/resolve/main/wikipedia-cn-20230720-filtered.json"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                while got < max_bytes:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    raw_chunks.append(chunk)
                    got += len(chunk)
            break
        except Exception as e:
            last_err = e
            raw_chunks.clear()
            got = 0
            print(f"  Mirror {base} failed: {e}", flush=True)
    if not raw_chunks:
        raise RuntimeError(f"Failed to stream wiki_zh: {last_err}")

    text_buf = b"".join(raw_chunks).decode("utf-8", errors="ignore")
    # Extract JSON "completion": "..." strings cleanly using incremental JSONDecoder
    decoder = json.JSONDecoder()
    clauses: List[str] = []
    n_articles = 0
    pos = text_buf.find("{")
    while pos != -1 and pos < len(text_buf):
        try:
            obj, end = decoder.raw_decode(text_buf, pos)
            comp = obj.get("completion", "") if isinstance(obj, dict) else ""
            if comp:
                clauses.extend(extract_clean_clauses(comp, min_len=6, max_len=60))
                n_articles += 1
            pos = text_buf.find("{", end)
        except json.JSONDecodeError:
            break

    out_path.write_text("\n".join(clauses) + "\n", encoding="utf-8")
    print(f"[wiki_zh] Parsed {n_articles} articles -> {len(clauses)} clauses ({out_path.stat().st_size/1e6:.1f} MB)")


def fetch_thucnews(max_train: int = 25_000, max_val: int = 4_000, max_test: int = 4_000) -> None:
    specs = [
        ("train", "thuc_news_text-train.arrow", max_train),
        ("valid", "thuc_news_text-validation.arrow", max_val),
        ("test", "thuc_news_text-test.arrow", max_test),
    ]
    for out_name, arrow_name, limit in specs:
        out_path = CORP_DIR / f"thucnews_{out_name}.txt"
        if out_path.exists() and out_path.stat().st_size > 500_000:
            print(f"[thucnews_{out_name}] Already exists: {out_path}")
            continue
        arrow_path = CORP_DIR / arrow_name
        if not arrow_path.exists():
            download_hf_file("seamew/THUCNewsText", arrow_name, arrow_path)
        ds = Dataset.from_file(str(arrow_path))
        clauses: List[str] = []
        for idx, row in enumerate(ds):
            if idx >= limit:
                break
            text = row.get("text", "") or ""
            clauses.extend(extract_clean_clauses(text, min_len=6, max_len=60)[:12])
        out_path.write_text("\n".join(clauses) + "\n", encoding="utf-8")
        # Remove large raw arrow cache after extracting clean clauses
        arrow_path.unlink(missing_ok=True)
        print(f"[thucnews_{out_name}] Saved {out_path} ({len(clauses)} clauses, {out_path.stat().st_size/1e6:.1f} MB)")


def main() -> None:
    CORP_DIR.mkdir(parents=True, exist_ok=True)
    fetch_common_chars()
    fetch_poetry_and_idioms()
    fetch_wiki_zh()
    fetch_thucnews()
    print("All open-source Chinese datasets downloaded successfully!")


if __name__ == "__main__":
    main()
