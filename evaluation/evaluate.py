import argparse
import csv
import json
import random

from contextlib import closing
from math import log2
from pathlib import Path
from statistics import mean

from src import Error
from src.bm25 import data_file, fields_dir, index_dir, load_papers, open_index, search
from src.field_weighting import field_weights


query_file = Path("evaluation/queries.json")
pool_file = Path("data/evaluation/pool.json")
score_file = Path("evaluation/results/metrics.csv")
cutoff = 10
modes = {
    "BM25": (False, False, False),
    "Query expansion": (True, False, False),
    "Field weighting": (False, True, False),
    "Citation reranking": (False, False, True),
    "Combined": (True, True, True),
}

# run each query with all five settings
def rank_queries(queries, papers, index, field_index):
    runs = {}
    with closing(open_index(index)) as base, closing(open_index(field_index)) as multi:
        for qid, query in queries.items():
            runs[qid] = {}
            for method, (expand, fields, citations) in modes.items():
                engine = multi if fields else base
                weights = field_weights if fields else None
                hits = search(
                    engine, papers, query, cutoff, expand=expand,
                    fields=weights, citations=citations,
                )
                runs[qid][method] = [paper["id"] for paper in hits]
    return runs



# all the unique papers found for each query
def pool_ids(runs):
    pool = {}
    for qid, methods in runs.items():
        pool[qid] = set()
        for ids in methods.values():
            pool[qid].update(ids)
    return pool

# shuffle the papers within each query for grading.
def make_pool(queries, papers, runs):
    rng = random.Random(410)
    rows = []
    for qid, ids in pool_ids(runs).items():
        order = sorted(ids)
        rng.shuffle(order)
        for pid in order:
            paper = papers[pid]
            rows.append({
                "query_id": qid,
                "query": queries[qid],
                "paper_id": pid,
                "title": paper["title"],
                "abstract": paper["abstract"],
            })
    return rows



# reads the grades from the csv
def load_grades(path):
    grades = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"query_id", "paper_id", "relevance"}.issubset(reader.fieldnames or []):
            raise Error("required columns: query_id, paper_id and relevance")
        for row in reader:
            value = (row["relevance"] or "").strip()
            if not value:
                continue
            if value not in ("0", "1", "2"):
                raise Error(f"bad grade on line {reader.line_num}")
            key = (row["query_id"], row["paper_id"])
            if key in grades:
                raise Error(f"duplicate grade on line {reader.line_num}")
            grades[key] = int(value)
    return grades


# fraction of the top k slots with a relevant paper
def precision_at_k(rels, k=cutoff):
    count = 0
    for grade in rels[:k]:
        if grade > 0:
            count += 1
    return count / k

# give papers near the top more credit
def dcg(rels, k):
    scores = []
    for rank, grade in enumerate(rels[:k], 1):
        gain = 2 ** grade - 1
        scores.append(gain / log2(rank + 1))
    return sum(scores)


# compare the DCG to the best possible ordering.
def ndcg_at_k(rels, grades_in_pool, k=cutoff):
    ideal = dcg(sorted(grades_in_pool, reverse=True), k)
    return dcg(rels, k) / ideal if ideal else 0.0


# works out the scores for each query and the averages
def evaluate(runs, grades):
    pool = pool_ids(runs)
    keys = set()
    for qid, ids in pool.items():
        for pid in ids:
            keys.add((qid, pid))
    missing = keys - grades.keys()
    extra = grades.keys() - keys
    if missing or extra:
        raise Error(f"grades: {len(missing)} missing, {len(extra)} extra")

    rows = []
    for qid, methods in runs.items():
        grades_in_pool = [grades[qid, pid] for pid in pool[qid]]
        for method, ids in methods.items():
            rels = [grades[qid, pid] for pid in ids]
            rows.append((qid, method, precision_at_k(rels), ndcg_at_k(rels, grades_in_pool)))

    avg = []
    for method in modes:
        scores = [(p, n) for _, name, p, n in rows if name == method]
        avg.append(("mean", method, mean(p for p, _ in scores), mean(n for _, n in scores)))
    return rows, avg


# make the grading pool or score a set of grades.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=data_file)
    parser.add_argument("--index", type=Path, default=index_dir)
    parser.add_argument("--field-index", type=Path, default=fields_dir)
    parser.add_argument("--queries", type=Path, default=query_file)
    commands = parser.add_subparsers(dest="mode", required=True)
    pool = commands.add_parser("pool")
    pool.add_argument("--out", type=Path, default=pool_file)
    score = commands.add_parser("score")
    score.add_argument("judgments", type=Path)
    score.add_argument("--out", type=Path, default=score_file)
    args = parser.parse_args()

    try:
        queries = json.loads(args.queries.read_text(encoding="utf-8"))
        if not queries:
            raise Error("no evaluation queries")
        papers = load_papers(args.data)
        runs = rank_queries(queries, papers, args.index, args.field_index)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.mode == "pool":
            rows = make_pool(queries, papers, runs)
            args.out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            print(f"saved {len(rows)} pairs to {args.out}")
            return

        grades = load_grades(args.judgments)
        rows, avg = evaluate(runs, grades)
        with args.out.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["query_id", "method", "precision_at_10", "ndcg_at_10"])
            writer.writerows(rows + avg)
        for _, method, p, n in avg:
            print(f"{method}: P@10 {p:.4f}, nDCG@10 {n:.4f}")
    except (Error, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

if __name__ == "__main__":
    main()
