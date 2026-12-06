import streamlit as st
from src import Error
from src.bm25 import data_file, fields_dir, index_dir, load_papers, open_index, search
from src.field_weighting import field_weights
from src.query_expansion import expansion_terms


# open the index once and reuse it.
@st.cache_resource(show_spinner=False)
def get_searcher(index):
    return open_index(index)


# search form and results
def main():
    st.set_page_config(page_title="Scientific Literature Search", layout="wide")
    st.title("Scientific Literature Search")
    page = st.container(border=True)

    with page.form("search", border=False):
        box, button = st.columns([5, 1], vertical_alignment="bottom")
        with box:
            query = st.text_input(
                "Search papers",
                placeholder="minimum wage and restaurant jobs",
                label_visibility="collapsed",
            )
        with button:
            submitted = st.form_submit_button("Search", type="primary", width="stretch")

        st.caption(
            "This document corpus covers economics. Try searching for minimum wage, housing rents or grocery prices. "
            "Leave all three boxes unchecked to use basic BM25."
        )
        st.caption("Ranking enhancements")
        with st.container(horizontal=True, gap="medium"):
            expand = st.checkbox("Query expansion")
            fields = st.checkbox("Field weighting")
            citations = st.checkbox("Citation boost")

    if not submitted:
        return
    if not query.strip():
        page.warning("empty query")
        return
    if not data_file.is_file():
        page.error("missing paper data. run python -m src.collect_data --manifest openalex_manifest.jsonl")
        return
    if not index_dir.is_dir():
        page.error("missing basic index. run python -m src.build_index")
        return
    if fields and not fields_dir.is_dir():
        page.error("missing field index. run python -m src.build_index --fields")
        return

    names = []
    if expand:
        names.append("Query expansion")
    if fields:
        names.append("Field weighting")
    if citations:
        names.append("Citation boost")

    try:
        with page, st.spinner("running..."):
            papers = load_papers(data_file)
            base = get_searcher(index_dir)
            base_rows = search(base, papers, query)
            if names:
                engine = base
                weights = None
                if fields:
                    engine = get_searcher(fields_dir)
                    weights = field_weights
                rows = search(engine, papers, query, expand=expand, fields=weights, citations=citations)
    except (Error, OSError, ValueError, RuntimeError) as error:
        page.error(f"search failed: {error}")
        return

    page.divider()
    left = page
    if names:
        left, right = page.columns(2, gap="medium")
    with left:
        st.header("Baseline BM25", anchor=False)
        st.caption("Standard keyword retrieval")
        show_results(base_rows, "base")

    if not names:
        return

    base_ranks = {}
    for rank, paper in enumerate(base_rows, 1):
        base_ranks[paper["id"]] = rank

    with right:
        st.header("Enhanced retrieval", anchor=False)
        st.caption(" + ".join(names))
        if expand:
            extra = expansion_terms(query)
            if extra:
                st.caption("added terms: " + ", ".join(extra))
        show_results(rows, "enhanced", base_ranks)

# show the papers in rank order
def show_results(rows, name, base_ranks=None):
    if not rows:
        st.info("no matches")
        return

    for rank, paper in enumerate(rows, 1):
        label = f"Rank {rank}"
        if base_ranks is not None:
            old = base_ranks.get(paper["id"])
            if old is None:
                label += " · New result"
            elif old > rank:
                label += f" · ↑{old - rank}"
            elif old < rank:
                label += f" · ↓{rank - old}"

        with st.container(border=True, gap="small"):
            st.caption(label)
            st.subheader(paper["title"], anchor=False)
            with st.expander("Abstract"):
                year = paper.get("publication_year") or "year unknown"
                count = paper.get("citation_count") or 0
                st.caption(f"{year} · {count:,} citations")
                st.text(paper.get("abstract") or "no abstract")
                url = paper.get("url") or ""
                if url.startswith(("https://", "http://")):
                    st.link_button("Open paper", url, key=f"{name}-{rank}")


if __name__ == "__main__":
    main()
