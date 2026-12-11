from app.fiche import build_fiche, places_in
from app.pipeline import Index
from app.search import (
    Chunk,
    build_bm25,
    hybrid_search,
    query_terms,
    split_into_chunks,
    tokenize,
)


def make_index(docs: dict[str, str]) -> Index:
    """Tiny in-memory index: {file name: text}."""
    meta, chunks = [], []
    for i, (name, text) in enumerate(docs.items()):
        meta.append({"id": f"{i:012x}", "name": name, "modified": "", "category": "dossier courant",
                     "localFile": "", "shareUrl": "", "fiche": build_fiche(name, text)})
        chunks += [Chunk(i, name, t) for t in split_into_chunks(text)]
    return Index(meta, chunks, build_bm25(chunks), None, None)


def test_tokenize_removes_accents_case_and_stopwords():
    assert tokenize("L'Énergie des Bâtiments à Nantes") == ["energie", "batiments", "nantes"]


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Phrase numéro {i} sur un stage en data science." for i in range(200))
    chunks = split_into_chunks(text, max_chars=300, overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 450 for c in chunks)
    assert chunks[0][-50:] in chunks[1]  # consecutive chunks overlap


def test_query_terms_weights():
    w = query_terms("stage en IA à Nantes", profile="python")
    assert "stage" not in w  # too generic in this corpus
    assert w["ia"] == 1.0 and w["nantes"] == 1.0
    assert w["machine"] == 0.35  # synonym
    assert w["python"] == 0.3  # profile counts less than the question


def test_places_from_cities_and_languages():
    assert places_in("Stage à Montréal") == ["Canada"]
    assert places_in("Internship in Geneva") == ["Suisse"]
    assert places_in("une réunion d'équipe") == []  # "réunion" (meeting) is not La Réunion


def test_fiche_extracts_facts():
    text = "Stage de 6 mois à Québec. Date limite de candidature : 31 octobre 2026. Contact : rh@example.com"
    f = build_fiche("ACME_Stage IA_Québec.pdf", text)
    assert f["company"] == "ACME"
    assert f["places"] == ["Canada"]
    assert "6 mois" in f["durations"]
    assert f["emails"] == ["rh@example.com"]
    assert "31 octobre 2026" in f["deadlines"][0]


def test_location_filter_and_title_bonus():
    index = make_index({
        "BOOK_70 offres.pdf": "Livret de 70 offres : data, IA, mécanique, énergie, logiciel à Paris. " * 20,
        "ACME_Développement d'agents IA_Nantes.pdf": "Développer des agents IA et des LLM pour nos clients à Nantes.",
        "MAPLE_Stage IA_Montréal.pdf": "Stage en intelligence artificielle à Montréal, Canada.",
    })
    hits = hybrid_search(index, "agents IA", None)
    assert index.docs[hits[0].doc_id]["name"].startswith("ACME")  # title match beats the booklet

    hits = hybrid_search(index, "stage IA au Canada quebec montreal", None, places=["Canada"])
    assert [index.docs[h.doc_id]["name"] for h in hits] == ["MAPLE_Stage IA_Montréal.pdf"]
