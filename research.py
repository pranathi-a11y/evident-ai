"""Rank sentence passages and compose a cited extractive summary."""
import math
import re
from collections import Counter
from reader import extract

STOP = set("""a an the in at from to of and or is are was were be by with do did does
what which who when why how where much many that for on during tell me about according
compare both each between across these their have has had can you please give show
documents sources data report reports it there per using used use s available""".split())
ALIASES = dict(produced="generate", generated="generate", production="generate",
               output="generate", generation="generate", installed="install",
               caused="cause", stores="store", storage="store", excluded="exclude",
               campuses="campus", panels="panel", readings="reading", produces="generate", generates="generate",
               located="location", started="start", batteries="battery", manages="manager")


def terms(text):
    return {ALIASES.get(w, w) for w in re.findall(r"\w+", text.lower()) if w not in STOP}


def passages(docs):
    for doc in docs:
        for page, text in enumerate(doc.get("pages") or [doc["text"]], 1):
            sentences = re.split(r"(?<=[.!?])\s+|\n\s*\n", text.strip())
            for number, sentence in enumerate(sentences, 1):
                words = sentence.split()
                for offset in range(0, len(words), 100):
                    quote = " ".join(words[offset:offset + 120])
                    yield dict(source=doc["name"], page=page, sentence=number, quote=quote)


def retrieve(question, docs):
    rows = list(passages(docs))
    keys = [terms(row["quote"]) for row in rows]
    freq = Counter(t for group in keys for t in group)
    query = terms(question)
    if not query:
        return []
    weights = {t: 1 + math.log((1 + len(rows)) / (1 + freq[t])) for t in query}
    ranked = []
    for row, group in zip(rows, keys):
        common = query & group
        score = sum(weights[t] for t in sorted(common)) / sum(weights[t] for t in sorted(query))
        if score >= 0.56:
            ranked.append((score, row))
    ranked.sort(key=lambda pair: -pair[0])
    if not ranked:
        return []
    best = ranked[0][0]
    selected = [row for score, row in ranked if score >= best - 0.12][:4]
    # Reject missing concepts even when a location matches well.
    covered = set().union(*(terms(row["quote"]) for row in selected))
    if any(freq[t] == 0 for t in query) or not query <= covered:
        return []
    if not re.search(r"\b(compare|both|and|versus|vs)\b", question.lower()):
        selected = [r for r in selected if query <= terms(r["quote"])]
    return selected


def answer(question, docs):
    rows = retrieve(question, docs)
    lines = []
    for i, row in enumerate(rows, 1):
        row["highlight"] = extract(question, row["quote"])
        # Preserve qualifiers, units and negation by citing the full sentence.
        lines.append(f'{row["quote"]} [{i}]')
    if len(rows) == 2 and "compare" in question.lower():
        values = [re.findall(r"(?<![\w.,+\-])([0-9]+(?:,[0-9]{3})*) (kWh|panels)\b", r["quote"]) for r in rows]
        supported = all(len(v) == 1 and v[0][0] in r["highlight"] for v, r in zip(values, rows))
        if supported and values[0][0][1] == values[1][0][1]:
            a, b = [int(v[0][0].replace(",", "")) for v in values]
            lines.append(f"Absolute difference: {abs(a-b):,} {values[0][0][1]} [1][2].")
    return {"answer": " ".join(lines) or "The provided sources do not contain enough evidence to answer this question.",
            "citations": rows}
