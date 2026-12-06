import argparse
import json
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from src import Error
from src.bm25 import data_file, fields_dir, index_dir, load_papers, open_index
from src.field_weighting import field_weights

# turn the paper records into a Lucene index.
def build_index(data, index, fields=False):
    if index.exists():
        raise Error(f"index already exists at {index}. use --index")

    papers = load_papers(data)
    if not papers:
        raise Error(f"no papers in {data}")

    index.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=index.parent) as folder:
        root = Path(folder)
        docs = root / "docs"
        docs.mkdir()
        with (docs / "papers.jsonl").open("w", encoding="utf-8") as file:
            for paper in papers.values():
                doc = {
                    "id": paper["id"],
                    "contents": paper["title"] + "\n" + paper["abstract"],
                }
                if fields:
                    doc["title"] = paper["title"]
                    doc["abstract"] = paper["abstract"]
                    doc["keywords"] = " ".join(paper.get("keywords") or [])
                file.write(json.dumps(doc, ensure_ascii=False) + "\n")

        tmp = root / "index"
        cmd = [
            sys.executable, "-m", "pyserini.index.lucene",
            "--collection", "JsonCollection",
            "--input", str(docs),
            "--index", str(tmp),
            "--generator", "DefaultLuceneDocumentGenerator",
            "--threads", "1",
        ]
        if fields:
            cmd.append("--fields")
            cmd.extend(field_weights)
        if subprocess.run(cmd).returncode:
            raise Error("index build failed")

        with closing(open_index(tmp)) as engine:
            total = engine.num_docs
        if total != len(papers):
            raise Error(f"indexed {total} papers instead of {len(papers)}")

        tmp.rename(index)
    return total

# pick an index path and build it
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=data_file)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--fields", action="store_true", help="index the title, abstract and keywords separately")
    args = parser.parse_args()

    index = args.index or (fields_dir if args.fields else index_dir)
    try:
        total = build_index(args.data, index, fields=args.fields)
    except (Error, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Indexed {total} papers in {index}.")


if __name__ == "__main__":
    main()
