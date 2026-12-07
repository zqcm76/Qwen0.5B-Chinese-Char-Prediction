"""Precompute Top-5 full-stroke candidates and Top-3 prefix candidates for all JSONL
datasets using FastStrokeEngine in parallel across CPU cores.

Preserves exact targets/contexts/strokes of existing splits so Scheme A (pure end-to-end)
and Scheme B+ (dual-channel candidate-augmented) are 100% apples-to-apples comparable.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List

from fast_stroke_engine import FastStrokeEngine
from stroke_utils import PROJECT_ROOT

_ENGINE: FastStrokeEngine | None = None


def _init_worker() -> None:
    global _ENGINE
    _ENGINE = FastStrokeEngine()


def _process_chunk(lines: List[str]) -> List[str]:
    assert _ENGINE is not None
    out: List[str] = []
    for line in lines:
        row = json.loads(line)
        full, pref = _ENGINE.query_both(row["strokes"], k_full=5, k_prefix=3)
        row["full_cands"] = full
        row["prefix_cands"] = pref
        out.append(json.dumps(row, ensure_ascii=False))
    return out


def enrich_file(path: Path, workers: int, chunk_size: int = 500) -> None:
    t0 = time.time()
    lines = path.read_text(encoding="utf-8").splitlines()
    chunks = [lines[i : i + chunk_size] for i in range(0, len(lines), chunk_size)]

    out_lines: List[str] = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for res in ex.map(_process_chunk, chunks):
            out_lines.extend(res)

    tmp_path = path.with_suffix(".jsonl.tmp")
    tmp_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    tmp_path.replace(path)
    dt = time.time() - t0
    print(f"[Enriched] {path.name:24s} ({len(out_lines):6d} rows) in {dt:.1f}s ({dt/max(len(out_lines),1)*1000:.2f} ms/row eff)", flush=True)


def main() -> None:
    workers = max(1, min(8, (os.cpu_count() or 4) - 1))
    print(f"Precomputing Top-5 full + Top-3 prefix candidates using {workers} CPU workers...", flush=True)
    for fn in [
        "val_5k.jsonl",
        "val_zero_ctx_2k.jsonl",
        "test_5k.jsonl",
        "train_80k.jsonl",
    ]:
        p = PROJECT_ROOT / "data" / fn
        if p.exists():
            enrich_file(p, workers=workers)
    print("All splits enriched with dual-channel candidates!")


if __name__ == "__main__":
    main()
