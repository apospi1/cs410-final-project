# Scientific Literature Search

This application lets users search economics papers using different retrieval methods. BM25 is the baseline. Users can apply query expansion, field weighting or citation boosting and compare the resulting rankings with basic BM25.

## Setup

The project was tested on Ubuntu in WSL 2 and requires Python 3.12 with venv support and the Java 21 JDK. It uses Pyserini to search the indexes and Streamlit to run the web app. Both packages are installed through requirements.txt.

Run the commands below in an Ubuntu terminal. On Windows with Ubuntu already installed through WSL, open Command Prompt and run wsl -d Ubuntu first. Make sure JAVA_HOME points to your Java 21 JDK directory.

Clone the repository, create and activate a virtual environment and install the dependencies.

git clone https://github.com/apospi1/cs410-final-project.git

cd cs410-final-project

python3.12 -m venv .venv

source .venv/bin/activate

python -m pip install "torch==2.10.0" --index-url https://download.pytorch.org/whl/cpu

python -m pip install -r requirements.txt

The indexes are included when you clone the repository, so you do not have to rebuild them. If you want to rebuild them, see the section below.

### Optional download and rebuild

To rebuild the index from the bundled data, run the two build commands below with data/processed/papers.jsonl.gz as the --data argument. To get a fresh copy from OpenAlex first, use all three commands as shown.

OpenAlex is a public catalog of research papers and the source of this project’s paper records. The OpenAlex manifest preserves the paper IDs, collection topics and original citation counts. Run these commands to restore the collection and build new indexes in separate folders.

python -m src.collect_data --manifest openalex_manifest.jsonl

python -m src.build_index --data data/processed/papers.jsonl --index indexes/rebuilt-papers

python -m src.build_index --data data/processed/papers.jsonl --fields --index indexes/rebuilt-fields

If OpenAlex asks for a key, set OPENALEX_API_KEY in your shell and rerun the restore. Titles, abstracts and keywords can change at OpenAlex over time. To collect a separate sample, use --limit 10 --output data/processed/sample.jsonl.

To use rebuilt indexes in the web app, move the two bundled index folders aside and put the rebuilt folders at indexes/papers and indexes/fields. Move data/processed/papers.jsonl.gz aside too so the app reads the restored papers.


## Run the app

python -m streamlit run app.py --server.address 127.0.0.1

Open http://127.0.0.1:8501 and run queries. With all boxes unchecked, the app shows one list of basic BM25 results. Turn on Citation boost and click Search again to compare the two rankings. The arrows show how far a paper moved compared with the baseline. New result means the paper was outside the baseline top ten. Open Abstract to see the abstract, citation count and paper link.

## Dataset

The document collection contains 500 research papers from OpenAlex, a public catalog of research publications. I collected 100 papers for each of five topics: minimum wage, housing rents, grocery prices, public transit and remote work. Each record includes the paper’s title, abstract, keywords, publication year when available, citation count and link. Both bundled indexes were built from this collection.

## How the search works

When you enter a query, the app uses BM25 to rank papers by how well their titles and abstracts match your search terms. With all boxes unchecked, you see the basic BM25 ranking. If you select one or more enhancements, the app shows the basic ranking on the left and the ranking with your selected enhancements on the right.

The project uses Pyserini to build two Lucene indexes. The first combines each paper’s title and abstract into one searchable field for basic BM25. The second keeps the title, abstract and keywords separate so the app can give matches in each field a different weight. The index-building code is in src/build_index.py. When you search, app.py calls src/bm25.py, which returns the ranked papers and looks up their titles, abstracts and links for display.


## Ranking methods

Query expansion adds related terms to help find papers that use different wording. For example, if you search for wfh, the app also searches for work from home and remote work. It runs BM25 once for your original query and once for the added terms. Each paper gets its original score plus 25% of its score from the added terms.

Field weighting gives more weight to a match in the title or keywords. The app calculates a separate BM25 score for each field, then adds the scores together. It counts the title score three times, the keyword score twice and the abstract score once. This helps papers move up when your search terms appear in their titles.

Citation boosting gives frequently cited papers a small boost among the top 100 text matches. The app uses a logarithm to reduce the gap between moderately cited and highly cited papers, then scales the citation scores from 0 to 1. With the default settings, a paper with zero citations gets no boost and the most cited paper in the group gets a 15% boost to its text score.

## Evaluation

I tested five search settings on the same 10 questions from evaluation/queries.json. I started with basic BM25, tested each of the three enhancements separately and then tested all three enhancements together.

For each question, I collected the top 10 papers from each setting. If several settings returned the same paper for the same question, I graded it once. I shuffled the papers for each question so their original rank was hidden during grading. This gave me 177 question–paper pairs to review. I read each title and abstract and assigned a grade of 0 if the paper was irrelevant, 1 if it partly answered the question or 2 if it directly answered the question. I evaluated each ranking with Precision@10 and nDCG@10 and averaged the scores across the 10 questions.


### Results

Across the 10 questions, 82 of the 100 results returned by basic BM25 were relevant. Query expansion returned 83. It had the highest average on both metrics, though the improvement over BM25 was small.

Averages across all 10 questions, listed as Precision@10 followed by nDCG@10:

Basic BM25: 0.820 and 0.712
BM25 with query expansion: 0.830 and 0.714
BM25 with field weighting: 0.740 and 0.624
BM25 with citation reranking: 0.800 and 0.693
BM25 with all three enhancements: 0.750 and 0.635

Field weighting scored lower than basic BM25 on average, but it improved the ordering for three of the ten questions. Citation reranking and the combined setting both scored below basic BM25 on average.

These results apply to this collection of 500 papers and these 10 questions. The evaluation only covers papers that appeared in at least one setting’s top 10, so it cannot tell us how many relevant papers all five settings missed.

Overall, query expansion slightly improved both Precision@10 and nDCG@10 compared with basic BM25. Field weighting and citation reranking each lowered both scores on average. Using all three enhancements together also performed worse than basic BM25 on these 10 questions.
