#!/usr/bin/env python3
"""Anka v2 — Çok-Çekirdekli Streaming Korpus + Gömülü Kopya Pencereleri Derleyicisi.

Parquet (örn. /mnt/g/veri/egitim/paket2/tekil-final/*.parquet) ve yerel .txt/.jsonl
kaynaklarından düşük bellek kullanımıyla uint16 train.bin, sızıntısız val.bin ve
provenans içeren train.bin.meta.json üretir.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import time
import unicodedata
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.compiler.core import CrystalCompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.frozen_guard import check_frozen_save_path
from src.llm.tokenizer import KristalTokenizer, Vocabulary

_WORKER_CTX: Dict[str, Any] = {}
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_LONG_TOK_RE = re.compile(r"\S{41,}")
_EMPTY_COMPILE_PACK: Dict[str, Any] = {
    "input": "",
    "language": "tr",
    "analyses": [],
    "best_surface": "",
    "token_vector": [],
    "needs_disambiguation": False,
}


_SPAM_SUBSTRINGS = (
    "forex", "casino", "deneme bonusu", "bahis siteleri", "canlı bahis",
    "slot oyunları", "slot oyna", "escort", "viagra", "cialis",
    "kripto sinyal", "kaldıraçlı işlem", "bonus veren siteler",
    "freespin", "sweet bonanza", "yasal bahis", "kaçak bahis", "betting",
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def doc_digest_int(text: str) -> int:
    digest = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def passes_quality_filter(
    text: str, min_chars: int = 120, spam_filter: bool = True
) -> bool:
    if not text:
        return False
    s = unicodedata.normalize("NFC", text).strip()
    if len(s) < min_chars:
        return False

    if spam_filter:
        low = s.lower()
        if any(bad in low for bad in _SPAM_SUBSTRINGS):
            return False

    allowed = 0
    for ch in s:
        if ch.isalpha() or ch.isspace() or ch.isdigit() or ch in ".,!?;:()'\"-/%–—":
            allowed += 1
    if allowed / len(s) < 0.70:
        return False

    words = s.split()
    if len(words) >= 20 and (len(set(words)) / len(words)) < 0.25:
        return False
    return True


def build_copy_window_ids(
    body_ids: List[int],
    doc_hash: int,
    block_size: int,
    bos_id: int,
    eos_id: int,
    belge_start_id: int,
    belge_end_id: int,
    output_start_id: int,
    dot_id: int,
    digit_ids: Optional[Sequence[int]] = None,
) -> Optional[List[int]]:
    """Belge içi gövde tokenlerinden 512-jetona sığan kopya/endüksiyon penceresi üretir."""
    if len(body_ids) < 80:
        return None

    mode = (doc_hash >> 8) % 100
    if mode < 45:
        max_doc = min(len(body_ids), max(80, block_size - 120))
        doc_slice = body_ids[:max_doc]
        if len(doc_slice) < 60:
            return None
        cue_len = 8
        start = min(len(doc_slice) // 3, max(0, len(doc_slice) - 32))
        if start + cue_len + 20 > len(doc_slice):
            start = max(0, len(doc_slice) - (cue_len + 24))
        cue = doc_slice[start : start + cue_len]
        ans_end = min(len(doc_slice), start + cue_len + 72)
        ans = doc_slice[start + cue_len : ans_end]
        if len(ans) < 16:
            return None
        seq = (
            [bos_id, belge_start_id]
            + doc_slice
            + [belge_end_id]
            + cue
            + [output_start_id]
            + ans
            + [eos_id]
        )
    elif mode < 80:
        seg_len = min(60, len(body_ids) // 2, max(20, (block_size - 8) // 2))
        if seg_len < 20:
            return None
        seg = body_ids[:seg_len]
        seq = [bos_id] + seg + [dot_id] + seg + [eos_id]
    else:
        if digit_ids and len(digit_ids) == 10:
            d_len = 6 + ((doc_hash >> 16) % 3)
            h_tmp = doc_hash >> 20
            digits = []
            for _ in range(d_len):
                digits.append(int(digit_ids[h_tmp % 10]))
                h_tmp //= 10
                if h_tmp == 0:
                    h_tmp = doc_hash ^ 0x9E3779B97F4A7C15
            seq = [bos_id] + digits + [dot_id] + digits + [eos_id]
        else:
            seg_len = min(60, len(body_ids) // 2, max(20, (block_size - 8) // 2))
            if seg_len < 20:
                return None
            seg = body_ids[:seg_len]
            seq = [bos_id] + seg + [dot_id] + seg + [eos_id]

    if len(seq) > block_size:
        return None
    return seq


def _init_worker(
    roots_path: str,
    vocab_path: str,
    zero_oov_lower: bool,
    min_chars: int,
    spam_filter: bool,
    val_mod: int,
    block_size: int,
    copy_ratio: float,
) -> None:
    lex = LexiconManager()
    lex.load_from_tsv(roots_path)
    graph = build_default_graph()
    vocab = Vocabulary()
    vocab.load(vocab_path, freeze=True)
    compiler = CrystalCompiler(lex, graph, vocab=vocab)
    orig_compile = compiler.compile
    compile_cache: Dict[str, Dict[str, Any]] = {}

    def _cached_compile(word: str) -> Dict[str, Any]:
        if len(word) > 36:
            return _EMPTY_COMPILE_PACK
        cached = compile_cache.get(word)
        if cached is not None:
            return cached
        res = orig_compile(word)
        if len(compile_cache) >= 250_000:
            compile_cache.clear()
        compile_cache[word] = res
        return res

    compiler.compile = _cached_compile  # type: ignore[method-assign]
    tokenizer = KristalTokenizer(
        compiler,
        vocab,
        verbose=False,
        literal_entity_mode=True,
        zero_oov_lower=zero_oov_lower,
    )
    _WORKER_CTX.clear()
    _WORKER_CTX.update(
        {
            "vocab": vocab,
            "tokenizer": tokenizer,
            "min_chars": min_chars,
            "spam_filter": spam_filter,
            "val_mod": val_mod,
            "block_size": block_size,
            "copy_ratio": copy_ratio,
            "unk_id": vocab.encode("<UNK>"),
            "bos_id": vocab.encode("<BOS>"),
            "eos_id": vocab.encode("<EOS>"),
            "belge_start_id": vocab.encode("<BELGE>"),
            "belge_end_id": vocab.encode("</BELGE>"),
            "output_start_id": vocab.encode("<OUTPUT>"),
            "dot_id": vocab.encode("."),
            "digit_ids": [vocab.encode(str(d)) for d in range(10)],
        }
    )


def _process_doc_batch(texts: Sequence[str]) -> Dict[str, Any]:
    ctx = _WORKER_CTX
    tok: KristalTokenizer = ctx["tokenizer"]
    min_chars: int = ctx["min_chars"]
    spam_filter: bool = ctx["spam_filter"]
    val_mod: int = ctx["val_mod"]
    block_size: int = ctx["block_size"]
    copy_ratio: float = ctx["copy_ratio"]
    unk_id: int = ctx["unk_id"]
    bos_id: int = ctx["bos_id"]
    eos_id: int = ctx["eos_id"]

    train_ids: List[int] = []
    val_ids: List[int] = []
    stats = {
        "docs_seen": 0,
        "docs_kept": 0,
        "docs_val": 0,
        "docs_train": 0,
        "unk_tokens": 0,
        "copy_windows": 0,
        "copy_tokens": 0,
    }

    threshold = int(round(copy_ratio * 10000.0))

    for raw in texts:
        stats["docs_seen"] += 1
        if not isinstance(raw, str):
            continue

        clean = _URL_RE.sub(" ", raw)
        clean = _LONG_TOK_RE.sub(" ", clean)
        clean = unicodedata.normalize("NFC", clean).strip()
        if not passes_quality_filter(clean, min_chars=min_chars, spam_filter=spam_filter):
            continue

        h = doc_digest_int(clean)
        ids = tok.encode(clean)
        if len(ids) < 8:
            continue

        stats["docs_kept"] += 1
        stats["unk_tokens"] += sum(1 for x in ids if x == unk_id)

        if val_mod > 0 and (h % val_mod == 0):
            stats["docs_val"] += 1
            val_ids.extend(ids)
            continue

        stats["docs_train"] += 1
        train_ids.extend(ids)

        if threshold > 0 and ((h // max(1, val_mod)) % 10000) < threshold:
            body = ids
            if body and body[0] == bos_id:
                body = body[1:]
            if body and body[-1] == eos_id:
                body = body[:-1]
            cwin = build_copy_window_ids(
                body,
                doc_hash=h,
                block_size=block_size,
                bos_id=bos_id,
                eos_id=eos_id,
                belge_start_id=ctx["belge_start_id"],
                belge_end_id=ctx["belge_end_id"],
                output_start_id=ctx["output_start_id"],
                dot_id=ctx["dot_id"],
                digit_ids=ctx["digit_ids"],
            )
            if cwin is not None:
                stats["copy_windows"] += 1
                stats["copy_tokens"] += len(cwin)
                train_ids.extend(cwin)

    return {
        "train": np.asarray(train_ids, dtype=np.uint16),
        "val": np.asarray(val_ids, dtype=np.uint16),
        "stats": stats,
    }


def _iter_parquet_batches(
    files: List[str],
    text_col: str,
    batch_size: int,
    max_docs_per_file: int = 0,
    prepend_title: bool = False,
) -> Iterator[Tuple[str, List[str]]]:
    pq = None
    duckdb_mod = None
    try:
        import pyarrow.parquet as _pq  # type: ignore

        pq = _pq
    except ImportError:
        try:
            import duckdb as _duckdb  # type: ignore

            duckdb_mod = _duckdb
        except ImportError as exc:
            raise RuntimeError(
                "Parquet okumak için 'pyarrow' veya 'duckdb' gereklidir."
            ) from exc

    for path in files:
        read_docs = 0
        if pq is not None:
            pf = pq.ParquetFile(path)
            col_names = pf.schema_arrow.names
            if text_col not in col_names:
                print(f"[ATLA] '{text_col}' kolonu yok: {path}", flush=True)
                continue
            use_title = prepend_title and ("title" in col_names)
            cols = ["title", text_col] if use_title else [text_col]
            for rb in pf.iter_batches(batch_size=batch_size, columns=cols):
                if use_title:
                    titles = rb.column(0).to_pylist()
                    texts = rb.column(1).to_pylist()
                    vals = [
                        f"{t}\n{x}" if t else x
                        for t, x in zip(titles, texts)
                        if isinstance(x, str)
                    ]
                else:
                    vals = rb.column(0).to_pylist()
                if max_docs_per_file > 0:
                    rem = max_docs_per_file - read_docs
                    if rem <= 0:
                        break
                    if len(vals) > rem:
                        vals = vals[:rem]
                read_docs += len(vals)
                if vals:
                    yield path, vals
                if max_docs_per_file > 0 and read_docs >= max_docs_per_file:
                    break
        else:
            con = duckdb_mod.connect()
            try:
                cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()]
                if text_col not in cols:
                    print(f"[ATLA] '{text_col}' kolonu yok: {path}", flush=True)
                    continue
                use_title = prepend_title and ("title" in cols)
                sel = f"title, {text_col}" if use_title else text_col
                cur = con.execute(f"SELECT {sel} FROM read_parquet('{path}')")
                while True:
                    rows = cur.fetchmany(batch_size)
                    if not rows:
                        break
                    if use_title:
                        vals = [f"{r[0]}\n{r[1]}" if r[0] else r[1] for r in rows if isinstance(r[1], str)]
                    else:
                        vals = [r[0] for r in rows]
                    if max_docs_per_file > 0:
                        rem = max_docs_per_file - read_docs
                        if rem <= 0:
                            break
                        if len(vals) > rem:
                            vals = vals[:rem]
                    read_docs += len(vals)
                    if vals:
                        yield path, vals
                    if max_docs_per_file > 0 and read_docs >= max_docs_per_file:
                        break
            finally:
                con.close()


def _iter_gts_batches(
    gts_path: str, batch_size: int, group_size: int = 6
) -> Iterator[Tuple[str, List[str]]]:
    buf: List[str] = []
    grp: List[str] = []
    with open(gts_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split("\t", 1)
            if len(parts) == 2:
                madde, anlam = parts[0].strip(), parts[1].strip()
                if madde and anlam:
                    grp.append(f"{madde}: {anlam}.")
            else:
                grp.append(s)
            if len(grp) >= group_size:
                buf.append(" ".join(grp))
                grp = []
                if len(buf) >= batch_size:
                    yield gts_path, buf
                    buf = []
    if grp:
        buf.append(" ".join(grp))
    if buf:
        yield gts_path, buf


def _iter_extra_text_batches(files: List[str], batch_size: int) -> Iterator[Tuple[str, List[str]]]:
    for path in files:
        ext = os.path.splitext(path)[1].lower()
        buf: List[str] = []
        if ext == ".jsonl":
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            txt = obj.get("text") or obj.get("content") or ""
                            if not txt and ("instruction" in obj or "output" in obj):
                                txt = line
                            if txt:
                                buf.append(txt)
                    except json.JSONDecodeError:
                        buf.append(line)
                    if len(buf) >= batch_size:
                        yield path, buf
                        buf = []
        else:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                para: List[str] = []
                for line in f:
                    s = line.strip()
                    if s:
                        para.append(s)
                    elif para:
                        buf.append(" ".join(para))
                        para = []
                        if len(buf) >= batch_size:
                            yield path, buf
                            buf = []
                if para:
                    buf.append(" ".join(para))
        if buf:
            yield path, buf


def build_corpus(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, "train.bin")
    val_path = os.path.join(args.out_dir, "val.bin")
    meta_path = os.path.join(args.out_dir, "train.bin.meta.json")

    check_frozen_save_path(train_path, allow_frozen_write=args.allow_frozen_write)
    check_frozen_save_path(val_path, allow_frozen_write=args.allow_frozen_write)

    parquet_files = sorted(glob.glob(args.parquet_glob, recursive=True)) if args.parquet_glob else []
    wiki_files = sorted(glob.glob(args.wiki_parquet_glob, recursive=True)) if args.wiki_parquet_glob else []
    extra_files = sorted(glob.glob(args.extra_txt_glob, recursive=True)) if args.extra_txt_glob else []
    gts_path = args.gts_txt if (args.gts_txt and os.path.exists(args.gts_txt)) else ""
    if not parquet_files and not wiki_files and not extra_files and not gts_path:
        raise RuntimeError(
            "Hiçbir girdi dosyası bulunamadı (--parquet-glob, --wiki-parquet-glob, --extra-txt-glob veya --gts-txt)."
        )

    # Deterministik dosya sırası (seed ile karıştırılmış dosya listesi çeşitlilik sağlar)
    rng = np.random.default_rng(args.seed)
    if len(parquet_files) > 1:
        perm = rng.permutation(len(parquet_files))
        parquet_files = [parquet_files[i] for i in perm]

    tmp_train = train_path + f".tmp.{os.getpid()}"
    tmp_val = val_path + f".tmp.{os.getpid()}"

    totals = {
        "docs_seen": 0,
        "docs_kept": 0,
        "docs_val": 0,
        "docs_train": 0,
        "unk_tokens": 0,
        "copy_windows": 0,
        "copy_tokens": 0,
        "train_tokens": 0,
        "val_tokens": 0,
    }
    used_sources: List[str] = []
    used_sources_set = set()

    def _source_batches() -> Iterator[Tuple[str, List[str]]]:
        for item in _iter_extra_text_batches(extra_files, args.batch_docs):
            yield item
        if gts_path:
            for item in _iter_gts_batches(gts_path, args.batch_docs):
                yield item
        if wiki_files:
            for item in _iter_parquet_batches(
                wiki_files, args.text_col, args.batch_docs, max_docs_per_file=0, prepend_title=True
            ):
                yield item
        if parquet_files:
            for item in _iter_parquet_batches(
                parquet_files, args.text_col, args.batch_docs, max_docs_per_file=args.max_docs_per_file, prepend_title=False
            ):
                yield item

    t0 = time.time()
    last_log = t0

    def _consume_result(res: Dict[str, Any], f_train: Any, f_val: Any) -> bool:
        nonlocal last_log
        st = res["stats"]
        for k in ("docs_seen", "docs_kept", "docs_val", "docs_train", "unk_tokens", "copy_windows", "copy_tokens"):
            totals[k] += st[k]

        tr_arr: np.ndarray = res["train"]
        va_arr: np.ndarray = res["val"]

        if tr_arr.size > 0 and totals["train_tokens"] < args.target_tokens:
            rem = args.target_tokens - totals["train_tokens"]
            slice_tr = tr_arr[:rem]
            slice_tr.tofile(f_train)
            totals["train_tokens"] += int(slice_tr.size)

        if va_arr.size > 0 and totals["val_tokens"] < args.val_tokens:
            rem_v = args.val_tokens - totals["val_tokens"]
            slice_va = va_arr[:rem_v]
            slice_va.tofile(f_val)
            totals["val_tokens"] += int(slice_va.size)

        now = time.time()
        if now - last_log >= 20.0:
            elapsed = max(0.001, now - t0)
            tok_s = (totals["train_tokens"] + totals["val_tokens"]) / elapsed
            unk_pct = 100.0 * totals["unk_tokens"] / max(1, totals["train_tokens"] + totals["val_tokens"])
            print(
                f"[KORPUS] train={totals['train_tokens']:,}/{args.target_tokens:,} | "
                f"val={totals['val_tokens']:,}/{args.val_tokens:,} | "
                f"kopya_win={totals['copy_windows']:,} | UNK={unk_pct:.3f}% | {tok_s:,.0f} tok/s",
                flush=True,
            )
            last_log = now

        return (totals["train_tokens"] >= args.target_tokens) and (totals["val_tokens"] >= args.val_tokens)

    with open(tmp_train, "wb") as f_train, open(tmp_val, "wb") as f_val:
        if args.workers <= 1:
            _init_worker(
                args.roots,
                args.vocab,
                args.zero_oov_lower,
                args.min_chars,
                args.spam_filter,
                args.val_mod,
                args.block_size,
                args.copy_ratio,
            )
            for src_path, batch in _source_batches():
                if src_path not in used_sources_set:
                    used_sources_set.add(src_path)
                    used_sources.append(src_path)
                res = _process_doc_batch(batch)
                if _consume_result(res, f_train, f_val):
                    break
        else:
            ctx = mp.get_context("spawn")
            max_inflight = args.workers * 3
            with ctx.Pool(
                processes=args.workers,
                initializer=_init_worker,
                initargs=(
                    args.roots,
                    args.vocab,
                    args.zero_oov_lower,
                    args.min_chars,
                    args.spam_filter,
                    args.val_mod,
                    args.block_size,
                    args.copy_ratio,
                ),
            ) as pool:
                pending = []
                done = False
                for src_path, batch in _source_batches():
                    if src_path not in used_sources_set:
                        used_sources_set.add(src_path)
                        used_sources.append(src_path)
                    pending.append(pool.apply_async(_process_doc_batch, (batch,)))
                    if len(pending) >= max_inflight:
                        res = pending.pop(0).get()
                        if _consume_result(res, f_train, f_val):
                            done = True
                            break
                if not done:
                    for fut in pending:
                        res = fut.get()
                        if _consume_result(res, f_train, f_val):
                            break

    os.replace(tmp_train, train_path)
    os.replace(tmp_val, val_path)

    elapsed = max(0.001, time.time() - t0)
    all_tokens = totals["train_tokens"] + totals["val_tokens"]
    meta = {
        "arch": "anka_v2",
        "block_size": args.block_size,
        "sozluk": args.vocab,
        "sozluk_sha256": sha256_file(args.vocab),
        "roots": args.roots,
        "zero_oov_lower": bool(args.zero_oov_lower),
        "seed": args.seed,
        "val_mod": args.val_mod,
        "val_leakage": 0,
        "val_split_rule": "blake2b(doc) % val_mod == 0 -> val only (never train)",
        "copy_ratio_config": args.copy_ratio,
        "copy_token_share": round(totals["copy_tokens"] / max(1, totals["train_tokens"]), 6),
        "unk_ratio": round(totals["unk_tokens"] / max(1, all_tokens), 6),
        "train_dosya": train_path,
        "train_sha256": sha256_file(train_path),
        "val_dosya": val_path,
        "val_sha256": sha256_file(val_path),
        "elapsed_sec": round(elapsed, 2),
        "tokens_per_sec": round(all_tokens / elapsed, 1),
        "totals": totals,
        "spam_filter": bool(args.spam_filter),
        "max_docs_per_file": args.max_docs_per_file,
        "sources_sample": used_sources[:100],
        "sources_count": len(used_sources),
    }
    tmp_meta = meta_path + f".tmp.{os.getpid()}"
    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    os.replace(tmp_meta, meta_path)

    print(
        f"[BİTTİ] train={totals['train_tokens']:,} tok | val={totals['val_tokens']:,} tok | "
        f"UNK={meta['unk_ratio']*100:.4f}% | kopya_pay={meta['copy_token_share']*100:.2f}% | "
        f"süre={elapsed:.1f}s ({meta['tokens_per_sec']:,.0f} tok/s)",
        flush=True,
    )
    return meta


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Anka v2 streaming corpus derleyici")
    p.add_argument("--parquet-glob", default="")
    p.add_argument("--wiki-parquet-glob", default="")
    p.add_argument("--gts-txt", default="")
    p.add_argument("--extra-txt-glob", default="")
    p.add_argument("--text-col", default="text")
    p.add_argument("--max-docs-per-file", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--vocab", default="data/rebuild/vocab_anka_r1_33114.json")
    p.add_argument("--roots", default="data/lexicon/roots.tsv")
    p.add_argument("--target-tokens", type=int, default=50_000_000)
    p.add_argument("--val-tokens", type=int, default=2_000_000)
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--copy-ratio", type=float, default=0.08)
    p.add_argument("--min-chars", type=int, default=120)
    p.add_argument("--spam-filter", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--val-mod", type=int, default=50)
    p.add_argument("--batch-docs", type=int, default=400)
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--zero-oov-lower", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--allow-frozen-write", action="store_true", default=False)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    build_corpus(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
