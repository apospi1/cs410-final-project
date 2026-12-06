from math import log1p
from src import Error

cite_weight = 0.15
cite_norm = "max"
pool_size = 100


# give text matches a small boost based on citations
def rerank(papers, weight=cite_weight, norm=cite_norm):
    if not 0 <= weight <= 1:
        raise Error("citation weight needs to be 0 to 1")
    if norm not in ("max", "minmax"):
        raise Error("use max or minmax for citation norm")
    if not papers or not weight:
        return papers

    text_max = max(paper["score"] for paper in papers) or 1
    counts = []
    for paper in papers:
        count = paper.get("citation_count") or 0
        counts.append(log1p(max(count, 0)))
    low = min(counts) if norm == "minmax" else 0
    span = max(counts) - low or 1

    rows = []
    for paper, count in zip(papers, counts):
        text = paper["score"] / text_max
        citations = (count - low) / span
        score = text * (1 + weight * citations)
        row = paper.copy()
        row["score"] = score
        rows.append(row)

    return sorted(rows, key=lambda paper: paper["score"], reverse=True)
