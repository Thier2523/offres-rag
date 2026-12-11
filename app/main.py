"""FastAPI service: search the offers, stream the offer cards then the LLM answer (NDJSON).

Run locally:  python -m app.main            (http://127.0.0.1:3210, API docs at /docs)
"""
from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import re
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import DATA_DIR, ROOT, load_config
from .fiche import PLACES, fiche_to_text, places_in
from .llm import chat_stream, embed, warm_up
from .pipeline import build_index, load_index, sync_box
from .search import hybrid_search, normalize

# basicConfig is a no-op if the host (e.g. uvicorn, pytest) already configured logging.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("offres_rag")
cfg = load_config()


class State:
    index = load_index()
    sync = {"running": False, "last": None, "next": None, "error": None, "result": None}
    lock = asyncio.Lock()


async def run_sync(reason: str) -> None:
    if State.lock.locked():
        return
    async with State.lock:
        State.sync.update(running=True, error=None)
        log.info("sync start (%s)", reason)
        try:
            result = await asyncio.to_thread(sync_box, cfg, lambda m: log.info("sync: %s", m.strip()))
            if result.changed or State.index is None:
                await asyncio.to_thread(build_index, cfg, lambda m: log.info("index: %s", m.strip()))
                State.index = await asyncio.to_thread(load_index)
            State.sync["result"] = {"total": result.total, "added": result.added, "updated": result.updated, "removed": result.removed}
            log.info("sync done: %d files, +%d ~%d -%d", result.total, result.added, result.updated, result.removed)
        except Exception as e:  # noqa: BLE001 - keep serving the current index
            State.sync["error"] = str(e)
            log.error("sync failed: %s", e)
        finally:
            State.sync.update(running=False, last=datetime.now(UTC).isoformat())


async def sync_loop() -> None:
    """Sync at startup, then every `syncEveryHours`: new offers on the Box are picked up automatically."""
    while True:
        await run_sync("startup" if State.sync["last"] is None else "scheduled")
        if not cfg.sync_every_hours:
            return
        delay = cfg.sync_every_hours * 3600
        State.sync["next"] = (datetime.now(UTC) + timedelta(seconds=delay)).isoformat()
        await asyncio.sleep(delay)


@asynccontextmanager
async def lifespan(_: FastAPI):
    task = asyncio.create_task(sync_loop())
    answer_model = cfg.chat if cfg.chat and cfg.chat.usable else cfg.fallback_chat
    asyncio.create_task(_safe_warm_up(answer_model))
    yield
    task.cancel()


async def _safe_warm_up(p) -> None:
    try:
        await warm_up(p)
    except Exception:  # noqa: BLE001
        log.warning("Ollama does not answer: start the Ollama app.")


app = FastAPI(title="Offres RAG", description="Question answering over the internship offers of the school Box.", lifespan=lifespan)


# ---------------------------------------------------------------- prompts
SYSTEM = """Tu es un assistant qui aide des élèves ingénieurs à trouver des stages dans les offres déposées par leur école.
Règles :
- Réponds en français, uniquement à partir des sources fournies. N'invente jamais un lieu, une date, une durée, un salaire ou un contact.
- Chaque source commence par une FICHE (faits extraits automatiquement) puis des EXTRAITS du document. Le lieu d'une offre est celui de la fiche ou des extraits ; si rien ne l'indique, écris « lieu non précisé ».
- Si aucune source ne correspond vraiment à la question (par ex. aucun stage dans le pays demandé), dis-le clairement d'abord, puis propose au plus 2 offres proches en expliquant en quoi elles diffèrent.
- Présente chaque offre pertinente : Entreprise — intitulé du poste [S#], puis Lieu · Durée / début · Date limite · Contact (« non précisé » si absent), puis pourquoi ça correspond (1 phrase).
- Cite toujours la source avec [S1], [S2]… Ne mélange pas les informations de deux sources.
- Le PROFIL décrit l'élève, pas les offres : n'écris jamais qu'une offre demande une compétence si ses EXTRAITS ne la mentionnent pas."""

# Short instructions for a small local model: the facts are already shown in the cards.
SYSTEM_LOCAL = """Tu aides un élève ingénieur à choisir un stage. Réponds en français, en 3 à 5 phrases, uniquement d'après les sources.
Dis quelles sources répondent le mieux à la question et pourquoi, en citant [S1], [S2]…
Le lieu d'une offre est indiqué dans sa FICHE : ne lui attribue jamais un autre pays.
Si aucune source ne correspond à un critère demandé (pays, domaine…), dis-le clairement.
Le PROFIL décrit l'élève, pas les offres : n'écris jamais qu'une offre demande une compétence si ses EXTRAITS ne la mentionnent pas.
Ne parle que des 1 ou 2 meilleures sources."""


def _title(name: str) -> str:
    parts = re.split(r"_| - ", Path(name).stem)[1:]
    return re.sub(r"\s+", " ", " · ".join(parts)).strip() or name


def _context(index, hits, chunk_limit: int, max_chars: int) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        d = index.docs[h.doc_id]
        extracts = "\n[…]\n".join(index.chunks[c].text[:max_chars] for c in h.chunks[:chunk_limit])
        blocks.append(f"[S{i}] Fichier : {d['name']}\nDéposé / modifié le : {d['modified'] or 'inconnu'}\n"
                      f"FICHE :\n{fiche_to_text(d['fiche'])}\nEXTRAITS :\n{extracts}")
    return "\n\n=====\n\n".join(blocks)


# ---------------------------------------------------------------- API
class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000, examples=["Y a-t-il des stages au Canada ?"])
    profile: str = Field(default="", max_length=1200, examples=["Python, machine learning, 6 mois"])


async def _answer(req: AskRequest):
    """Yield NDJSON events: sources (instant) -> notice? -> model -> token* -> done."""
    emit = lambda obj: json.dumps(obj, ensure_ascii=False) + "\n"
    index = State.index
    question, profile = req.question.strip(), req.profile.strip()
    places = places_in(question)
    # "Canada" must also match offers that only say "Québec" or "Montréal".
    place_words = " ".join(w for p in places if p != "France" for w in PLACES[p])
    qvec = None
    if index.embed_model and cfg.embeddings and cfg.embeddings.usable:
        try:
            qvec = normalize((await asyncio.to_thread(embed, cfg.embeddings, [f"{question}\n{profile}"]))[0])
        except Exception as e:  # noqa: BLE001
            log.warning("query embedding failed, keyword search only: %s", e)
    hits = hybrid_search(index, f"{question} {place_words}", qvec, profile=profile, places=places, max_docs=6)

    yield emit({"type": "sources", "places": places, "sources": [{
        "ref": f"S{i}", "company": index.docs[h.doc_id]["fiche"]["company"], "title": _title(index.docs[h.doc_id]["name"]),
        "name": index.docs[h.doc_id]["name"], "modified": index.docs[h.doc_id]["modified"],
        "category": index.docs[h.doc_id]["category"], "file": f"/file/{index.docs[h.doc_id]['id']}",
        "fiche": index.docs[h.doc_id]["fiche"], "placeMatch": h.place_match,
        "excerpt": index.chunks[h.chunks[0]].text[:300]} for i, h in enumerate(hits, 1)]})
    if not hits:
        yield emit({"type": "token", "text": "Aucune offre ne correspond. Essaie avec un métier, une compétence, une entreprise ou une ville."})
        yield emit({"type": "done"})
        return
    if places and not any(h.place_match for h in hits):
        yield emit({"type": "notice", "text": f"Aucune offre trouvée pour : {', '.join(places)}. Voici les plus proches."})

    today = datetime.now().strftime("%d/%m/%Y")

    def user_msg(subset, chunk_limit, max_chars):
        where = f"\nLieu(x) demandé(s) : {', '.join(places)}" if places else ""
        return (f"Date du jour : {today}\nQuestion : {question}\n"
                f"PROFIL de l'élève (ce que l'élève sait faire, pas ce que les offres demandent) : {profile or 'non fourni'}{where}"
                f"\n\nSOURCES :\n\n{_context(index, subset, chunk_limit, max_chars)}")

    providers = []
    for p in (cfg.chat, cfg.fallback_chat):
        if p and p.usable and not any((q.provider, q.model) == (p.provider, p.model) for q in providers):
            providers.append(p)
    errors = []
    for p in providers:
        yield emit({"type": "model", "model": p.model, "local": p.local})
        try:
            if p.local:  # small CPU model: less context, shorter answer, so it stays fast
                messages = [{"role": "system", "content": SYSTEM_LOCAL}, {"role": "user", "content": user_msg(hits[:3], 1, 700)}]
                stream = chat_stream(p, messages, max_tokens=260, num_ctx=3072)
            else:
                messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(hits, 2, 1200)}]
                stream = chat_stream(p, messages, max_tokens=1200)
            async for piece in stream:
                yield emit({"type": "token", "text": piece})
            yield emit({"type": "done"})
            return
        except Exception as e:  # noqa: BLE001 - try the next provider
            errors.append(f"{p.model}: {e}")
            yield emit({"type": "notice", "text": f"{p.model} indisponible, essai du modèle suivant…"})
    yield emit({"type": "error", "error": "Aucun modèle n’a pu rédiger de synthèse (les offres restent valables). " + " | ".join(errors)})
    yield emit({"type": "done"})


@app.post("/api/ask", summary="Search the offers and stream the answer (NDJSON)")
async def ask(req: AskRequest):
    if State.index is None:
        raise HTTPException(503, "The index is being built, retry in a minute.")
    return StreamingResponse(_answer(req), media_type="application/x-ndjson")


@app.get("/api/health", summary="Index, model and sync status")
async def health():
    idx = State.index
    answer_model = cfg.chat if cfg.chat and cfg.chat.usable else cfg.fallback_chat
    return {"ready": idx is not None, "documents": len(idx.docs) if idx else 0, "chunks": len(idx.chunks) if idx else 0,
            "search": "hybride" if idx and idx.embed_model else "mots-clés", "chatModel": answer_model.model, "sync": State.sync}


@app.post("/api/sync", status_code=202, summary="Check the Box for new offers now")
async def sync_now():
    asyncio.create_task(run_sync("manual"))
    return {"started": True}


@app.get("/file/{file_id}", summary="Open the original offer")
async def get_file(file_id: str):
    if not re.fullmatch(r"[0-9a-f]{12}", file_id) or State.index is None:
        raise HTTPException(404, "File not found.")
    doc = next((d for d in State.index.docs if d["id"] == file_id), None)
    if not doc:
        raise HTTPException(404, "File not found.")
    path = DATA_DIR / doc["localFile"]
    media = mimetypes.guess_type(doc["name"])[0] or "application/octet-stream"
    return FileResponse(path, media_type=media, headers={"Content-Disposition": f"inline; filename*=UTF-8''{quote(doc['name'])}"})


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def home():
    return (ROOT / "index.html").read_text(encoding="utf-8")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=cfg.port)
