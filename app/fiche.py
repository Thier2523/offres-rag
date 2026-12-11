"""Rule-based "fact sheet" of an offer: company, location, duration, deadline, start, contacts.

These facts are shown as-is in the UI and given to the LLM first, which limits hallucinations.
"""
from __future__ import annotations

import re
from pathlib import Path

from .search import tokenize

# country -> words that designate it (French, English, known cities). Compared without accents.
PLACES: dict[str, list[str]] = {
    "France": ["france", "paris", "nantes", "lyon", "toulouse", "bordeaux", "rennes", "lille", "grenoble", "marseille", "angers",
               "saint nazaire", "st nazaire", "le mans", "niort", "brest", "quimper", "montpellier", "strasbourg", "compiegne",
               "guyancourt", "colomiers", "carquefou", "saint herblain", "arcueil", "nanterre", "courbevoie", "la defense", "clichy",
               "bagneux", "aubervilliers", "montreuil", "la rochelle", "pau", "fougeres", "besancon", "saint ouen", "castres",
               "la ciotat", "aix", "le cannet", "montaigu", "les herbiers", "pace", "bruz"],
    "Canada": ["canada", "quebec", "montreal", "sherbrooke", "toronto", "vancouver", "ottawa"],
    "États-Unis": ["etats unis", "usa", "united states", "new york", "boston", "california", "californie", "san francisco"],
    "Allemagne": ["allemagne", "germany", "deutschland", "berlin", "munich", "munchen", "hamburg", "stuttgart", "frankfurt"],
    "Belgique": ["belgique", "belgium", "bruxelles", "brussels", "liege", "gand", "anvers"],
    "Suisse": ["suisse", "switzerland", "geneve", "geneva", "zurich", "lausanne", "bale"],
    "Espagne": ["espagne", "spain", "barcelone", "barcelona", "madrid", "valence"],
    "Italie": ["italie", "italy", "milan", "rome", "turin"],
    "Royaume-Uni": ["royaume uni", "united kingdom", "uk", "angleterre", "england", "londres", "london", "ecosse"],
    "Pays-Bas": ["pays bas", "netherlands", "hollande", "rotterdam", "eindhoven", "delft"],
    "Luxembourg": ["luxembourg"],
    "Monaco": ["monaco"],
    "Portugal": ["portugal", "lisbonne", "lisbon", "porto"],
    "Suède": ["suede", "sweden", "stockholm"],
    "Norvège": ["norvege", "norway", "oslo"],
    "Danemark": ["danemark", "denmark", "copenhague"],
    "Irlande": ["irlande", "ireland", "dublin"],
    "Inde": ["inde", "india", "mumbai", "bangalore", "delhi"],
    "Singapour": ["singapour", "singapore"],
    "Chine": ["chine", "china", "shanghai", "pekin", "beijing"],
    "Japon": ["japon", "japan", "tokyo"],
    "Cambodge": ["cambodge", "cambodia", "phnom penh"],
    "Togo": ["togo", "lome"],
    "Maroc": ["maroc", "morocco", "casablanca", "rabat"],
    "Australie": ["australie", "australia", "sydney", "melbourne"],
    "Brésil": ["bresil", "brazil", "sao paulo"],
    "Chili": ["chili", "chile", "santiago"],
    "La Réunion": ["ile de la reunion", "univ reunion", "universite de la reunion", "saint denis de la reunion"],
}


def _flat(text: str) -> str:
    return f" {' '.join(tokenize(text, keep_stopwords=True))} "


def places_in(text: str) -> list[str]:
    t = _flat(text)
    return [country for country, words in PLACES.items() if any(f" {w} " in t for w in words)]


def _uniq(items, limit: int) -> list[str]:
    seen, out = set(), []
    for s in (x.strip() for x in items):
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out[:limit]


def _snippets(text: str, pattern: re.Pattern, limit: int, width: int = 110) -> list[str]:
    out = []
    for m in pattern.finditer(text):
        start = max(0, m.start() - 25)
        out.append(re.sub(r"\s+", " ", text[start:start + width]))
        if len(out) >= limit:
            break
    return _uniq(out, limit)


MONTHS = (r"(?:janvier|f[ée]vrier|mars|avril|mai|juin|juillet|ao[uû]t|septembre|octobre|novembre|d[ée]cembre|january|february"
          r"|march|april|may|june|july|august|september|october|november|december|jan|feb|sept?|oct|nov|dec)")
DATE = rf"(?:\d{{1,2}}[/.-]\d{{1,2}}[/.-]\d{{2,4}}|\d{{1,2}}(?:er)?\s+{MONTHS}\s+\d{{4}}|{MONTHS}\s+\d{{4}})"
DURATION = re.compile(r"\b(\d{1,2}\s*(?:(?:à|a|-|–|ou)\s*\d{1,2}\s*)?(?:mois|months?|semaines|weeks))\b", re.IGNORECASE)
DEADLINE = re.compile(rf"(?:date limite|deadline|avant le|jusqu'au|au plus tard|closing date|apply by)[^\n]{{0,60}}?{DATE}", re.IGNORECASE)
START = re.compile(rf"(?:d[ée]but|d[ée]marrage|start(?:ing)?(?: date)?|à partir de|from)[^\n]{{0,40}}?{DATE}", re.IGNORECASE)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def build_fiche(name: str, text: str) -> dict:
    head = text[:6000]
    stem = Path(name).stem
    company = re.split(r"_| - ", stem)[0].strip()
    places_name = places_in(stem)
    places_text = [p for p in places_in(head) if p not in places_name]
    return {
        "company": company,
        "places": places_name or places_text[:4],
        "placesMentioned": places_text[:6],
        "durations": _uniq((re.sub(r"\s+", " ", m.group(1)) for m in DURATION.finditer(f"{name}\n{head}")), 4),
        "deadlines": _snippets(text, DEADLINE, 3),
        "start": _snippets(head, START, 2),
        "emails": _uniq(EMAIL.findall(text), 4),
    }


def fiche_to_text(f: dict) -> str:
    lines = [f"Entreprise / émetteur : {f['company']}",
             f"Lieu(x) déduit(s) : {', '.join(f['places']) or 'non trouvé'}"]
    if f.get("placesMentioned"):
        lines.append(f"Autres lieux cités dans le texte : {', '.join(f['placesMentioned'])}")
    lines.append(f"Durée : {' ; '.join(f['durations']) or 'non trouvée'}")
    lines.append(f"Date limite : {' | '.join(f['deadlines']) or 'non trouvée'}")
    if f["start"]:
        lines.append(f"Début : {' | '.join(f['start'])}")
    lines.append(f"Contact : {', '.join(f['emails']) or 'non trouvé'}")
    return "\n".join(lines)
