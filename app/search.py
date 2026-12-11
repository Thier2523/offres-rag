"""Chunking, BM25 index, vector search and hybrid fusion (Reciprocal Rank Fusion)."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

STOP = set("""a au aux avec ce ces cet cette dans de des du elle en et est etre eux il ils je la le les leur leurs lui ma mais
me meme mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous
y d l j m n s t c sont ont avez as ai ete fait faire peut peux plus tres tout tous toute toutes quel quelle quels quelles quoi
comment combien ya the of and or to in on for with by an is are be as at from that this these those it its i you we they my
your our me do does can could would should will what which who how any some there here has have was were""".split())

# Too generic in this corpus: ignored in questions only.
QUERY_STOP = set("""stage stages stagiaire stagiaires offre offres internship internships intern poste postes trouve trouver
cherche recherche existe existent disponible disponibles propose proposent liste donne donner moi travailler travail veux
voudrais aimerais mois months semaines""".split())

SYNONYMS = [
    ["ia", "ai", "artificielle", "artificial", "intelligence", "machine", "learning", "deep", "llm", "agents", "genai"],
    ["data", "donnees", "science", "scientist", "analyst", "analytics"],
    ["logiciel", "software", "developpement", "developer", "developpeur", "dev"],
    ["energie", "energy", "energetique", "renewable", "renouvelable", "enr"],
    ["mecanique", "mechanical", "structures", "structure"],
    ["robotique", "robotics", "robot", "automatisation", "automation"],
    ["batiment", "construction", "genie", "civil", "btp", "building"],
    # French <-> English: many offers are written in English.
    ["jumeau", "twin"], ["numerique", "digital"], ["acier", "steel", "metal", "metallurgie"], ["laminage", "rolling"],
    ["fluides", "fluid", "cfd", "aerodynamique", "aerodynamics"], ["simulation", "modelisation", "modeling", "modelling"],
    ["materiaux", "materials", "material"], ["chimie", "chemistry", "chemical"], ["logistique", "logistics", "supply"],
    ["neurones", "neural", "reseaux"], ["vision", "image", "images", "imagerie", "imaging"],
    ["securite", "cybersecurite", "security", "cyber"], ["embarque", "embarques", "embedded"],
    ["finance", "financial", "banque", "banking"], ["conseil", "consulting", "consultant"],
]

WORD = re.compile(r"[a-z0-9]+")


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    words = WORD.findall(strip_accents(str(text)).lower())
    return words if keep_stopwords else [w for w in words if w not in STOP]


def split_into_chunks(text: str, max_chars: int = 1200, overlap: int = 200) -> list[str]:
    """Sentence-aware chunks of ~max_chars; consecutive chunks share `overlap` characters."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text) if p and p.strip()]
    chunks, current = [], ""
    for part in parts:
        if current and len(current) + len(part) + 1 > max_chars:
            chunks.append(current)
            current = current[-overlap:] + " " + part
        else:
            current = f"{current} {part}" if current else part
        while len(current) > max_chars * 1.5:  # a single huge "sentence" (tables, lists)
            chunks.append(current[:max_chars])
            current = current[max_chars - overlap:]
    if current.strip():
        chunks.append(current)
    return chunks


@dataclass
class Chunk:
    doc_id: int
    name: str
    text: str
    tf: Counter = field(default_factory=Counter)
    length: int = 0


@dataclass
class Bm25:
    df: Counter
    avg_len: float
    n: int


def build_bm25(chunks: list[Chunk]) -> Bm25:
    df: Counter = Counter()
    total = 0
    for c in chunks:
        tf = Counter(tokenize(c.text))
        for w in tokenize(c.name):  # the file name summarises the offer: counts double
            tf[w] += 2
        c.tf, c.length = tf, sum(tf.values())
        total += c.length
        df.update(tf.keys())
    return Bm25(df=df, avg_len=total / max(1, len(chunks)), n=len(chunks))


def query_terms(query: str, profile: str = "") -> dict[str, float]:
    """Question words weigh 1, synonyms 0.35, profile words 0.3 (the profile guides, the question decides)."""
    useful = lambda t: t not in QUERY_STOP and not t.isdigit()  # noqa: E731
    weights: dict[str, float] = {t: 1.0 for t in tokenize(query) if useful(t)}
    for group in SYNONYMS:
        if any(weights.get(t) == 1.0 for t in group):
            for t in group:
                weights.setdefault(t, 0.35)
    for t in tokenize(profile):
        if useful(t):
            weights.setdefault(t, 0.3)
    return weights


def bm25_rank(chunks: list[Chunk], bm25: Bm25, query: str, profile: str = "", k1: float = 1.2, b: float = 0.6) -> list[tuple[int, float]]:
    terms = query_terms(query, profile)
    out = []
    for i, c in enumerate(chunks):
        score = 0.0
        for t, w in terms.items():
            tf = c.tf.get(t)
            if not tf:
                continue
            df = bm25.df[t]
            idf = math.log(1 + (bm25.n - df + 0.5) / (df + 0.5))
            score += w * idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * c.length / bm25.avg_len))
        if score > 0:
            out.append((i, score))
    return sorted(out, key=lambda x: -x[1])


def normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def vector_rank(vectors: list[list[float] | None] | None, qvec: list[float] | None) -> list[tuple[int, float]]:
    if not vectors or not qvec:
        return []
    out = [(i, sum(a * b for a, b in zip(v, qvec, strict=False))) for i, v in enumerate(vectors) if v]
    return sorted(out, key=lambda x: -x[1])


@dataclass
class Hit:
    doc_id: int
    score: float = 0.0
    chunks: list[int] = field(default_factory=list)
    place_match: float = 0.0


def hybrid_search(index, query: str, qvec=None, profile: str = "", places: list[str] | None = None,
                  max_docs: int = 6, chunks_per_doc: int = 2) -> list[Hit]:
    """Fuse BM25 and vector rankings (RRF), group by document, then re-rank with title and location signals."""
    places = places or []
    rankings = [r for r in (bm25_rank(index.chunks, index.bm25, query, profile)[:300], vector_rank(index.vectors, qvec)[:300]) if r]
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (i, _) in enumerate(ranking):
            fused[i] = fused.get(i, 0.0) + 1 / (60 + rank)
    by_doc: dict[int, Hit] = {}
    for i, score in sorted(fused.items(), key=lambda x: -x[1]):
        c = index.chunks[i]
        hit = by_doc.setdefault(c.doc_id, Hit(c.doc_id))
        if len(hit.chunks) < chunks_per_doc:
            hit.chunks.append(i)
            hit.score += score if len(hit.chunks) == 1 else score * 0.3
    docs = list(by_doc.values())

    # Title bonus: an offer called "AI agents development" beats a 70-offer booklet that mentions AI once.
    main_terms = [t for t, w in query_terms(query).items() if w == 1.0]
    if main_terms:
        for d in docs:
            name_tokens = set(tokenize(index.docs[d.doc_id]["name"]))
            d.score *= 1 + sum(t in name_tokens for t in main_terms) / len(main_terms)

    if places:  # the question names a country/city: prefer offers located there
        for d in docs:
            fiche = index.docs[d.doc_id]["fiche"]
            if any(p in places for p in fiche["places"]):
                d.place_match = 1.0
            elif any(p in places for p in fiche.get("placesMentioned", [])):
                d.place_match = 0.5
            d.score *= 3 if d.place_match == 1 else 1.5 if d.place_match else 0.4
        if any(d.place_match for d in docs):
            docs = [d for d in docs if d.place_match]
    return sorted(docs, key=lambda d: -d.score)[:max_docs]
