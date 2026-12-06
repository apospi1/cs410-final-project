import argparse
import json
import os
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import requests
from src import Error

api_url = "https://api.openalex.org/works"
work_fields = "id,title,abstract_inverted_index,keywords,publication_year,cited_by_count,doi,primary_location"
topics = [
    '"minimum wage" employment restaurants',
    '"housing supply" rents',
    '"food prices" household spending',
    '"fare-free" public transit ridership',
    '"remote work" local spending',
]
out_file = Path("data/processed/papers.jsonl")


# fetch one page from OpenAlex and retry temporary errors.
def get_page(params, headers):
    for i in range(3):
        try:
            res = requests.get(api_url, params=params, headers=headers, timeout=30)
        except (requests.ConnectionError, requests.Timeout) as error:
            if i == 2:
                raise Error("openalex connection failed") from error
            time.sleep(2 ** i)
            continue

        if res.ok:
            return res.json()["results"]

        if res.status_code in (401, 403):
            raise Error(
                "openalex access denied. check OPENALEX_API_KEY"
            )

        if res.status_code not in (429, 500, 502, 503, 504) or i == 2:
            raise Error(f"openalex http {res.status_code}")

        wait = res.headers.get("Retry-After", "")
        time.sleep(min(int(wait), 30) if wait.isdigit() else 2 ** i)

# put the words back in order
def read_abstract(words):
    parts = []
    for word, spots in words.items():
        for pos in spots:
            parts.append((pos, word))
    parts.sort()
    return " ".join(word for pos, word in parts).strip()

# saves the fields we use
def make_paper(work, topic):
    pid = work.get("id")
    title = (work.get("title") or "").strip()
    words = work.get("abstract_inverted_index") or {}
    if not pid or not title or not words:
        return None

    abstract = read_abstract(words)
    if not abstract:
        return None

    keywords = []
    for item in work.get("keywords") or []:
        name = item.get("display_name")
        if name:
            keywords.append(name)

    loc = work.get("primary_location") or {}
    return {
        "id": pid,
        "title": title,
        "abstract": abstract,
        "keywords": keywords,
        "publication_year": work.get("publication_year"),
        "citation_count": work.get("cited_by_count") or 0,
        "url": work.get("doi") or loc.get("landing_page_url") or pid,
        "source_license": loc.get("license"),
        "collection_topic": topic,
    }


# send the api key if there is one
def api_headers():
    key = os.getenv("OPENALEX_API_KEY")
    if key:
        return {"Authorization": f"Bearer {key}"}
    return {}


# get a set of papers split across the topics.
def collect(limit):
    headers = api_headers()
    papers = []
    seen = set()
    count, extra = divmod(limit, len(topics))

    for i, topic in enumerate(topics):
        target = count
        if i < extra:
            target += 1
        if target == 0:
            break

        size = min(100, target)
        params = {
            "search": topic,
            "filter": "type:article,has_abstract:true,language:en",
            "select": work_fields,
            "per_page": size,
        }

        added = 0
        for page in range(1, 10000 // size + 1):
            params["page"] = page
            works = get_page(params, headers)
            for work in works:
                paper = make_paper(work, topic)
                if paper is None or paper["id"] in seen:
                    continue

                seen.add(paper["id"])
                papers.append(paper)
                added += 1
                if added == target:
                    break

            if added == target or len(works) < size:
                break

        if added != target:
            raise Error(f"got {added} of {target} papers for {topic}")
        print(f"{topic}: {added}")

    return papers


# download the saved ids and keep the original citation counts
def restore(path):
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            pid = row.get("id", "")
            topic = row.get("collection_topic")
            citations = row.get("citation_count")
            if not isinstance(pid, str) or not re.fullmatch(r"https://openalex[.]org/W[0-9]+", pid):
                raise Error(f"bad openalex id {pid}")
            if pid in seen:
                raise Error(f"duplicate openalex id {pid}")
            if not isinstance(topic, str) or type(citations) is not int or citations < 0:
                raise Error(f"bad manifest data for {pid}")
            seen.add(pid)
            rows.append(row)

    if not rows:
        raise Error("empty openalex manifest")

    headers = api_headers()
    papers = []
    for start in range(0, len(rows), 100):
        batch = rows[start:start + 100]
        ids = [row["id"].rsplit("/", 1)[-1] for row in batch]
        params = {"filter": "openalex:" + "|".join(ids), "select": work_fields, "per_page": 100}
        works = {work["id"]: work for work in get_page(params, headers)}
        for row in batch:
            pid = row["id"]
            paper = make_paper(works.get(pid, {}), row["collection_topic"])
            if paper is None:
                raise Error(f"missing title or abstract for {pid}")
            paper["citation_count"] = row["citation_count"]
            papers.append(paper)
    return papers


# download the papers and write the JSONL file.
def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int)
    mode.add_argument("--manifest", type=Path, help="restore the fixed OpenAlex collection by ID")
    parser.add_argument("--output", type=Path, default=out_file)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    try:
        papers = restore(args.manifest) if args.manifest else collect(args.limit or 10)
    except (Error, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as folder:
        tmp = Path(folder) / "papers.jsonl"
        with tmp.open("w", encoding="utf-8") as file:
            for paper in papers:
                file.write(json.dumps(paper, ensure_ascii=False) + "\n")
        tmp.replace(args.output)

    print(f"Saved {len(papers)} papers to {args.output}")

if __name__ == "__main__":
    main()
