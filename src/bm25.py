import argparse
import gzip
import json
from contextlib import closing
from pathlib import Path
from src import Error
from src.citation_reranking import pool_size, cite_norm, cite_weight, rerank
from src.collect_data import read_abstract
from src.field_weighting import field_weights, bm25_scores
from src.query_expansion import expanded_scores, expansion_terms


data_file = Path("data/processed/papers.jsonl.gz")
if not data_file.is_file():
    data_file = data_file.with_suffix("")
index_dir = Path("indexes/papers")
fields_dir = Path("indexes/fields")

# read the paper file into a dict by id
def load_papers(path):
    if not path.is_file():
        raise Error(f"missing paper data at {path}")
    papers = {}
    read = gzip.open if path.suffix == ".gz" else open
    with read(path, "rt", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            paper = json.loads(line)
            pid = paper["id"]
            if pid in papers:
                raise Error(f"duplicate paper id {pid}")
            if "abstract_inverted_index" in paper:
                paper["abstract"] = read_abstract(paper.pop("abstract_inverted_index"))
            papers[pid] = paper
    return papers

# opens a local Lucene index
def open_index(path):
    if not path.is_dir():
        raise Error(f"missing index at {path}")

    from pyserini.search.lucene import LuceneSearcher

    return LuceneSearcher(str(path))



# run the query with the chosen settings and add paper details.
def search(
    engine, papers, query, top_k=10, expand=False, fields=None, citations=False,
    citation_weight=cite_weight, citation_norm=cite_norm,
):
    if top_k < 1:
        raise Error("top_k needs to be 1 or more")
    query = query.strip()
    if not query:
        return []

    limit = max(top_k, pool_size) if citations else top_k
    extra = expansion_terms(query) if expand else []
    if extra:
        scores = expanded_scores(engine, query, extra, fields=fields)[:limit]
    else:
        scores = bm25_scores(engine, query, limit, fields)

    rows = []
    for pid, score in scores:
        paper = papers.get(pid)
        if paper is None:
            raise Error(f"missing paper for index id {pid}")
        row = paper.copy()
        row["score"] = score
        rows.append(row)
    if citations:
        rows = rerank(rows, weight=citation_weight, norm=citation_norm)
    return rows[:top_k]



# terminal search
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--expand", action="store_true", help="add related search terms")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--data", type=Path, default=data_file)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--fields", action="store_true", help="weight the title, abstract and keywords")
    parser.add_argument("--citations", action="store_true", help="boost matching papers using citation counts")
    parser.add_argument("--citation-weight", type=float, default=cite_weight)
    parser.add_argument("--citation-norm", choices=("max", "minmax"), default=cite_norm)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if not args.query.strip():
        parser.error("empty query")

    index = args.index or (fields_dir if args.fields else index_dir)
    weights = field_weights if args.fields else None
    try:
        papers = load_papers(args.data)
        with closing(open_index(index)) as engine:
            rows = search(
                engine, papers, args.query, args.top_k, expand=args.expand, fields=weights,
                citations=args.citations, citation_weight=args.citation_weight,
                citation_norm=args.citation_norm,
            )
    except (Error, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    extra = expansion_terms(args.query) if args.expand else []
    if extra:
        print("added terms: " + ", ".join(extra))

    label = "Field-weighted BM25" if args.fields else "BM25"
    if extra:
        label = "Expanded " + label
    if args.citations:
        label = "Reranked score"
    if not rows:
        print("no matches")
    for rank, paper in enumerate(rows, 1):
        year = paper.get("publication_year") or "Year unknown"
        print(f"{rank}. {paper['title']} ({year})")
        line = f"   {label}: {paper['score']:.4f}"
        if args.citations:
            line += f" | Citations: {paper.get('citation_count') or 0}"
        print(f"{line} | {paper['url']}")


if __name__ == "__main__":
    main()
