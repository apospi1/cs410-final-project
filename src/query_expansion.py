import re
from src.field_weighting import bm25_scores


groups = [
    ("wfh", "work from home", "remote work"),
    ("public transit", "public transport"),
    ("fare free", "zero fare", "free public transit"),
    ("grocery price", "food price"),
    ("housing construction", "new housing supply"),
    ("minimum wage", "wage floor"),
]
extra_weight = 0.25

# look up related terms missing from the query
def expansion_terms(query):
    query = re.sub(r"[\W_]+", " ", query.lower())
    query = " " + query.strip() + " "
    extra = []
    for group in groups:
        missing = []
        for term in group:
            if f" {term} " not in query and f" {term}s " not in query:
                missing.append(term)
        if len(missing) < len(group):
            extra.extend(missing)
    return extra


# add a smaller score for matches on the extra terms.
def expanded_scores(searcher, query, extra, fields=None):
    scores = dict(bm25_scores(searcher, query, searcher.num_docs, fields))
    for pid, score in bm25_scores(searcher, " ".join(extra), searcher.num_docs, fields):
        scores[pid] = scores.get(pid, 0) + extra_weight * score

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)
