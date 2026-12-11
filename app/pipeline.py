"""Box sync -> data/files + documents.json, then index build (chunks, BM25, optional embeddings).

CLI:  python -m app.pipeline           # sync the Box + rebuild the index
      python -m app.pipeline --index   # rebuild the index only
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from . import box
from .config import DATA_DIR, FILES_DIR, Config, load_config
from .extract import clean_text, extract_text
from .fiche import build_fiche
from .llm import embed
from .search import Bm25, Chunk, build_bm25, normalize, split_into_chunks

DOCS_FILE = DATA_DIR / "documents.json"
INDEX_FILE = DATA_DIR / "index.json"
EMB_FILE = DATA_DIR / "embeddings.json"


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)  # atomic: the server never reads a half-written file


@dataclass
class SyncResult:
    total: int
    added: int
    updated: int
    removed: int

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.removed)


def sync_box(cfg: Config, log=print) -> SyncResult:
    """Download only new or modified files; delete local copies of files removed from the Box."""
    FILES_DIR.mkdir(parents=True, exist_ok=True)
    previous = {d["id"]: d for d in _read_json(DOCS_FILE, [])}
    records, added, updated = [], 0, 0
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        share, files = box.list_share(client, cfg.share_url, cfg.include_archives)
        if not files:
            raise RuntimeError("No supported document in the Box folder.")
        for f in files:
            fid = box.file_id(f.href)
            ext = box.extension(f.name)
            local_file = f"files/{fid}{ext}"
            local_path = DATA_DIR / local_file
            old = previous.get(fid)
            unchanged = (old and local_path.exists() and old["bytes"] == f.bytes
                         and old["modified"] == f.modified and old.get("text") is not None)
            text = old.get("text") if old else None
            if not unchanged:
                log(f"  {'updated' if old else 'new'}: {f.name}")
                box.download(client, f.url, local_path)
                text = clean_text(extract_text(local_path, ext))
                if old:
                    updated += 1
                else:
                    added += 1
            if not text:
                text = f"Texte non extrait automatiquement (image ou PDF scanné). Nom du fichier : {f.name}"
            records.append({"id": fid, "name": f.name, "path": f.path, "modified": f.modified, "bytes": f.bytes,
                            "etag": f.etag, "category": f.category, "localFile": local_file,
                            "shareUrl": share.share_url, "text": text})
    keep = {r["id"] for r in records}
    removed = 0
    for fid, old in previous.items():
        if fid not in keep:
            removed += 1
            log(f"  removed from the Box: {old['name']}")
            (DATA_DIR / old["localFile"]).unlink(missing_ok=True)
    _write_json(DOCS_FILE, records)
    return SyncResult(len(records), added, updated, removed)


def _emb_key(model: str, text: str) -> str:
    return hashlib.sha1(f"{model}\n{text}".encode()).hexdigest()


def build_index(cfg: Config, log=print) -> None:
    records = _read_json(DOCS_FILE, None)
    if records is None:
        raise RuntimeError("No documents yet: run the sync first.")
    docs, chunks = [], []
    for r in records:
        doc_id = len(docs)
        docs.append({"id": r["id"], "name": r["name"], "modified": r["modified"], "category": r["category"],
                     "localFile": r["localFile"], "shareUrl": r["shareUrl"], "fiche": build_fiche(r["name"], r["text"])})
        chunks.extend({"docId": doc_id, "name": r["name"], "text": t} for t in split_into_chunks(r["text"]))

    embed_model = None
    p = cfg.embeddings
    if p and p.usable:
        embed_model = f"{p.provider}:{p.model}"
        cache = _read_json(EMB_FILE, {})
        todo = [(i, _emb_key(embed_model, f"{c['name']}\n{c['text']}")) for i, c in enumerate(chunks)]
        todo = [(i, k) for i, k in todo if k not in cache]
        if todo:
            log(f"  computing embeddings for {len(todo)} chunks ({embed_model})…")
        for s in range(0, len(todo), p.batch_size):
            part = todo[s:s + p.batch_size]
            vecs = embed(p, [f"{chunks[i]['name']}\n{chunks[i]['text']}" for i, _ in part])
            for (_, k), v in zip(part, vecs, strict=True):  # one vector per input, or fail loudly
                cache[k] = [round(x, 5) for x in normalize(v)]
            if (s // p.batch_size) % 10 == 9:
                _write_json(EMB_FILE, cache)
                log(f"    {min(s + p.batch_size, len(todo))} / {len(todo)}")
            if p.delay_ms:
                time.sleep(p.delay_ms / 1000)
        used = {}
        for c in chunks:
            k = _emb_key(embed_model, f"{c['name']}\n{c['text']}")
            used[k] = cache[k]
        _write_json(EMB_FILE, used)

    _write_json(INDEX_FILE, {"createdAt": datetime.now(UTC).isoformat(), "embedModel": embed_model,
                             "docs": docs, "chunks": chunks})
    mode = "hybrid (keywords + embeddings)" if embed_model else "keywords only (BM25)"
    log(f"Index ready: {len(docs)} documents, {len(chunks)} chunks, {mode} search.")


@dataclass
class Index:
    docs: list[dict]
    chunks: list[Chunk]
    bm25: Bm25
    embed_model: str | None
    vectors: list[list[float] | None] | None


def load_index() -> Index | None:
    raw = _read_json(INDEX_FILE, None)
    if not raw or "docs" not in raw:
        return None
    chunks = [Chunk(c["docId"], c["name"], c["text"]) for c in raw["chunks"]]
    vectors = None
    if raw.get("embedModel"):
        cache = _read_json(EMB_FILE, {})
        vectors = [cache.get(_emb_key(raw["embedModel"], f"{c.name}\n{c.text}")) for c in chunks]
    return Index(raw["docs"], chunks, build_bm25(chunks), raw.get("embedModel"), vectors)


def main(argv: list[str]) -> None:
    cfg = load_config()
    if "--index" not in argv:
        print("Syncing with the Box…")
        s = sync_box(cfg)
        print(f"Box: {s.total} files ({s.added} new, {s.updated} updated, {s.removed} removed).")
    build_index(cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
