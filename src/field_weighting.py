
field_weights = {"title": 3.0, "abstract": 1.0, "keywords": 2.0}


# gets BM25 scores and applies field weights when given
def bm25_scores(searcher, query, top_k, fields=None):
    if not fields:
        hits = searcher.search(query, k=top_k)
        return [(hit.docid, hit.score) for hit in hits]

    scores = {}
    for field, weight in fields.items():
        if not weight:
            continue
        hits = searcher.search(query, k=searcher.num_docs, fields={field: 1.0})
        for hit in hits:
            scores[hit.docid] = scores.get(hit.docid, 0) + weight * hit.score

    rows = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return rows[:top_k]
