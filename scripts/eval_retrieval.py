"""Retrieval evaluation on questions whose correct offer is known (no LLM call).

Usage:  python -m scripts.eval_retrieval
"""
from __future__ import annotations

import re

from app.config import load_config
from app.fiche import PLACES, places_in
from app.llm import embed
from app.pipeline import load_index
from app.search import hybrid_search, normalize

CASES = [
    ("Y a-t-il des stages au Canada ?", r"MERKUR|SHERBROOKE"),
    ("Je cherche un stage en Suisse", r"ALPENDA"),
    ("Stages en Belgique ?", r"STRATEC|RAYSUN|BECOVER"),
    ("internship in India in embedded software", r"EMBEDOS"),
    ("Stage data science à Monaco", r"DIETSMANN"),
    ("Stage data scientist à Nantes", r"BNP PARIBAS_2027_Offre de stage Data Scientist|FRUGGR|GEOFIT"),
    ("Je veux travailler sur des agents IA et des LLM", r"ASTEC|TAKIMA|IRT JULES VERNE - Stage ingénieur\(e\) - Développement|CAPTRAIN_Sujet de stage 2027_Analyse|EverEver"),
    ("stage sur le béton bas carbone", r"CERIB"),
    ("hydrodynamique et ingénierie navale", r"AKTIS|LHEEA|CHANTIERS"),
    ("énergétique du bâtiment à Bordeaux", r"AMODEV SO"),
    ("robotique pour le contrôle non destructif par ultrasons", r"IRT JULES VERNE - Stage ingénieur\(e\) - Robotisation"),
    ("jumeau numérique et laminage de l'acier", r"ARCELOR"),
    ("traitement d'images et vision par ordinateur", r"MBDA|EUROPE TECHNOLOGIES_Offre de stage 2|IRT JULES VERNE - Stage ingénieur\(e\) - Identification"),
    ("stage en hydroélectricité", r"MOULINS DEMAIN"),
    ("cybersécurité et renseignement", r"DGSE|DGA"),
    ("stage humanitaire en Afrique", r"UVUE TOGO|LIFE TIME"),
]


def main() -> None:
    cfg = load_config()
    index = load_index()
    if index is None:
        raise SystemExit("No index: run `python -m app.pipeline` first.")
    use_vec = bool(index.embed_model and cfg.embeddings and cfg.embeddings.usable)
    print(f"{'Hybrid' if use_vec else 'Keyword'} search over {len(index.docs)} documents\n")
    top1 = top3 = top6 = 0
    for question, expected in CASES:
        places = places_in(question)
        place_words = " ".join(w for p in places if p != "France" for w in PLACES[p])
        qvec = normalize(embed(cfg.embeddings, [question])[0]) if use_vec else None
        hits = hybrid_search(index, f"{question} {place_words}", qvec, places=places, max_docs=6)
        names = [index.docs[h.doc_id]["name"] for h in hits]
        rank = next((i for i, n in enumerate(names) if re.search(expected, n)), -1)
        top1 += rank == 0
        top3 += 0 <= rank < 3
        top6 += rank >= 0
        mark = "OK " if 0 <= rank < 3 else "~  " if rank >= 0 else "X  "
        print(f"{mark} {question}  -> rank {rank + 1 if rank >= 0 else '-'}")
        if rank != 0 and names:
            print(f"      1st: {names[0][:90]}")
    n = len(CASES)
    print(f"\nTop-1: {top1}/{n}   Top-3: {top3}/{n}   Top-6 (sent to the LLM): {top6}/{n}")


if __name__ == "__main__":
    main()
