# project-IIA

Text mining on Portuguese case law: area-of-law classification, topics,
extraction of cited legal provisions and similar-ruling search on the rulings
of the Porto Court of Appeal (dgsi.pt). The paper is in `report/`.

## Quick start

Tested with Python 3.14.7 (the test-set run; the cross-validation in the
paper ran on Python 3.13.7).

```bash
make setup      # pinned packages (requirements.txt), NLTK data, spaCy model
make table      # rebuilds the corpus and reproduces the main results table
make results    # the other results of the paper (except the agreement and the cost, see below)
make paper      # report/main.pdf
make help       # every command
```

`make table` runs, in order, the scraper (only if `dataset/jtrp.json` is
missing), the labels, the frozen split, the cross-validation and the test-set
evaluation, and writes `report/generated/tab_classification.tex`. Without the
corpus download it takes 56 min on an Apple M1 Pro; the cross-validation took
about 3 h on one of our Windows laptops. Seeds are
fixed (42) and versions pinned, so `git diff results/ report/generated/`
afterwards should show only timestamps, run times and hardware (the TF-IDF
test results were identical in all three of our runs). Use another interpreter with
`make table PY=/path/to/python`; every target first checks that the packages
import.

## Repository layout

```
project-IIA/
├── Makefile                    one command per stage (make help)
├── README.md
├── requirements.txt            pinned versions
│
├── scripts/                    the code, one folder per stage
│   ├── paths.py                every file and folder the scripts use
│   ├── data/                   scrape_dgsi, labels, split, corpus_stats, zipf
│   ├── text/                   clean_text, preprocess, rulings, term_contexts
│   ├── classification/         classify, per_class_ci, error_texts
│   ├── annotation/             annotation_sample, agreement
│   ├── extraction/             entities (rules), extract
│   ├── topics/                 topics, lda, check_cv_gensim, naming
│   ├── similarity/             similarity, judging
│   ├── cost.py                 time and memory of topics, extraction, similarity
│   └── demo.py, demo_terminal.py   the whole pipeline on one new ruling
│
├── dataset/                    corpus metadata (in git)
│   ├── jtrp_index.csv          the rulings used, with fingerprints
│   ├── jtrp_labels.csv         area-of-law labels
│   ├── jtrp_split.csv          frozen development/test split
│   └── raw/                    pages, caches, models (not in git)
│
├── annotation/                 everything written by people
│   ├── citations/              sample, guidelines, gold files, adjudication
│   ├── similarity/             frozen queries, relevance judgements
│   └── topics/                 naming guidelines, topic names, comparison
│
├── results/                    machine output, one folder per task
│   ├── corpus/                 statistics, labels, split, cleaning, Zipf, ...
│   ├── annotation/             sample and inter-annotator agreement
│   ├── classification/         cross-validation, test set, errors
│   ├── topics/                 NMF, LDA, gensim check, naming agreement
│   ├── extraction/
│   ├── similarity/             precision@5 and agreement
│   └── cost/                   time and memory per stage
│
└── report/                     the paper (LNCS, LaTeX)
    ├── main.tex
    ├── generated/              tables written by the scripts
    └── figures/                figures written by the scripts
```

Scripts import each other as packages (`from text.clean_text import ...`):
each one adds `scripts/` to `sys.path`, so `python scripts/<stage>/<script>.py`
works from any folder.

# Dataset

The corpus is scraped directly from the DGSI legal databases (www.dgsi.pt):
rulings of the Tribunal da Relação do Porto (`jtrp`) from 2022-01-01 to
2026-10-31, with metadata, summary (Sumário) and full text (Texto Integral).

The raw data is **not** redistributed in this repository (dgsi.pt terms of use,
GDPR). Instead, the repository contains `dataset/jtrp_index.csv`, the list of
the exact rulings used, and a script that downloads them again.

## Rebuilding the corpus used in the paper

```bash
pip install -r requirements.txt
python scripts/data/scrape_dgsi.py            # ~10k rulings, ~3 h at 1 request/s
```

Because `dataset/jtrp_index.csv` is in the repository, the script does **not**
search dgsi.pt again: it downloads exactly the rulings listed in the index, so
rulings published or reclassified after our snapshot do not change the corpus.

Each row of the index has a `sha256` fingerprint of the ruling's content as we
downloaded it. After rebuilding, the script compares every ruling with its
fingerprint and prints either

    parse: all rulings with a fingerprint match the snapshot

or the ids of the rulings that were edited on dgsi.pt since the snapshot.
Rulings that were removed from dgsi.pt are reported as failed downloads.

The download can be interrupted at any time: rerunning the same command only
fetches the pages that are still missing.

## Corpus statistics

```bash
python scripts/data/corpus_stats.py           # offline, ~15 s, ~5.5 GB of RAM
```

Prints and saves to `results/corpus/corpus_stats.json` every number about the corpus
used in the paper: rulings per year, duplicates removed, missing full texts,
summary and full-text lengths, descriptors, court sections, and the duplicate
rate of the earlier Apify export (only if `dataset/jtrp_results.json.bak` is
present).

## Area-of-law labels

```bash
python scripts/data/labels.py                 # offline, ~15 s, ~5.5 GB of RAM
```

Derives the label of every ruling (civil, criminal or labour) from its court
section and writes `dataset/jtrp_labels.csv` and `results/corpus/labels.json`
(distribution, rules, excluded rulings with the reason).

## Text cleaning

```bash
python scripts/text/clean_text.py             # offline, ~3 min, ~5.5 GB of RAM
```

The full texts name the court section, the lower court, the case number and
the judges, which give away the label. `scripts/text/clean_text.py` cuts the header
and the signatures and masks these in the whole text; other scripts import it:

```python
from text.clean_text import clean_full_text, clean_summary, judge_names_re

judges = judge_names_re(corpus)
text = clean_full_text(ruling["full_text"], judges)
```

Run on its own, it checks the cleaning on the corpus and writes
`results/corpus/cleaning.json` (how often each rule applies, leak words per label
before and after cleaning, empty texts).

## Development/test split

```bash
python scripts/data/split.py                  # offline, ~10 s, ~5.5 GB of RAM
```

Puts every ruling in the development set (`dev`) or the test set (`test`):
the test set holds the rulings of 2026, and all rulings of the same
proceedings stay on one side. It writes `dataset/jtrp_split.csv` and
`results/corpus/split.json` (rule, counts per side, label and year). The split is
frozen: use the test set only for the final results, and the `group` column
to keep proceedings together in cross-validation folds.

## Pre-processing

```bash
python -m nltk.downloader stopwords rslp      # once
python -m spacy download pt_core_news_sm-3.8.0 --direct   # once
python scripts/text/preprocess.py                  # offline, ~7 min, ~5.5 GB of RAM
python scripts/text/preprocess.py --show 034ab5a7  # one ruling through every step
```

Tokenises the texts cleaned by `scripts/text/clean_text.py`, keeping `art.º`,
`n.º`, `al.` and ordinals such as `483.º` as single tokens, and measures the
vocabulary of the development set after each optional step: lower case, NLTK
Portuguese stopwords, our list of legal stopwords (`LEGAL_STOPWORDS`), and RSLP
stemming or spaCy lemmas. It writes `results/corpus/preprocessing.json` and the table
`report/generated/tab_vocabulary.tex`. The first run cleans every labelled
ruling once and caches the result in `dataset/raw/cache/`; the cache is rebuilt
automatically when `clean_text.py`, the labels or the split change, and
`classify.py` reuses it.

## Area-of-law classification

```bash
python scripts/classification/classify.py cv     # development set only, ~40 min
python scripts/classification/classify.py cv --embeddings sentence-transformers/paraphrase-multilingual-mpnet-base-v2   # 50 min (M1 Pro) to 3 h on a CPU
python scripts/classification/classify.py test   # the test set, ONCE, ~40 min
```

`cv` does every choice on the development set, with 5-fold cross-validation
(stratified by label, each proceedings in one fold, seed 42): the
pre-processing pipeline; the input (summary, first 1,000 words of the full
text, full text), the representation (TF-IDF of words, of words and bigrams,
of character n-grams, and optionally sentence embeddings) and the classifier
(majority class, Complement Naive Bayes, logistic regression, linear SVM) with
its hyperparameters; and an ablation of the best configuration. It writes
`results/classification/` (`cv.json`, `cv_results.csv`, `ablation.csv`, folds
and out-of-fold predictions) and the tables `tab_cv_preprocessing.tex` and
`tab_ablation.tex` in `report/generated/`. `cv.json` also lists the 20 most
informative terms per area, to check that no section or judge name gives the
label away.

`test` refits the configurations chosen by `cv` on the whole development set
and evaluates them once on the test set: macro-F1 with a 95% bootstrap
interval, per-class precision, recall and F1, the confusion matrix
(`report/figures/confusion.pdf`), training and inference time and peak memory.
It writes `results/classification/test.json`, the misclassified rulings for
the error analysis (`errors.csv`, ids only) and
`report/generated/tab_classification.tex`. It refuses to run a second time;
`--force` overrides this, and the paper must then say so.

The fields `procedural_type`, `descriptors`, `case_number`,
`judge_rapporteur` and `notes` are never used, as they give the label away.

```bash
python scripts/text/term_contexts.py Fim Adjunto parecer   # development set only
```

Shows, for each word, the share of development rulings of each area that
contain it and a few passages around it, to check whether an informative term
is legal content or a trace of a court section's template.

```bash
python scripts/classification/per_class_ci.py   # seconds, no corpus needed
```

Adds 95% intervals for per-class precision and recall of the chosen classifier
to the F1 intervals of `test`, without touching the test set again: it rebuilds
the test predictions from the labels and `errors.csv`, redraws the same
bootstrap resamples as `test` (and checks that it reproduces their F1
intervals), and writes `results/classification/per_class_ci.json` and
`report/generated/tab_perclass_ci.tex`.


## Annotation sample

```bash
python scripts/annotation/annotation_sample.py      # offline, ~10 s, ~5.5 GB of RAM
```

Draws 100 rulings of the test set (in proportion to the labels, seed 42) for
the manual annotation of cited legal provisions, the first 20 of them for two
annotators, plus five pilot rulings of the development set. Each ruling is
annotated on its summary and on a passage of the full text
(`annotation_passage` in the script, which the extractor imports). It writes
`annotation/citations/jtrp_sample.csv`, `results/annotation/annotation_sample.json` and one text
file per ruling for the annotators in `dataset/raw/annotation/` (not in git).
The sample is frozen. How to annotate: `annotation/citations/guidelines.md`.

## Inter-annotator agreement

```bash
python scripts/annotation/agreement.py --annotators <a> <b>                # offline, ~1 s
python scripts/annotation/agreement.py --annotators <a> <b> --set pilot    # the five pilot rulings
```

Compares `annotation/citations/gold_<a>.csv` and `annotation/citations/gold_<b>.csv` on the 20
rulings annotated by both: Cohen's kappa on whether each part cites a
provision, and the positive specific agreement on the cited provisions
(articles, and with number and letter), with 95% bootstrap intervals. It
writes `results/annotation/agreement.json` and `annotation/citations/adjudication.csv`, one row per
provision written by only one annotator, for the annotators to decide
together (`keep` or `drop`, with a reason); a file with decisions is never
overwritten.

The committed `results/annotation/agreement*.json` were measured on 17 Nov,
before the adjudication. The gold files were corrected afterwards, so running
the script again now measures agreement after discussion (higher), not the
independent agreement reported in the paper. For this reason `make results`
does not rerun it.

## Topics in civil rulings

```bash
python scripts/topics/topics.py
```

The NMF models use TF-IDF on cleaned civil summaries. We compare 5, 8, 12
and 16 topics on the development split, using sliding-window coherence
(`c_v`) as the primary criterion. For each model we also assign rulings to
their strongest topic and compute mean silhouette using cosine distance
between their TF-IDF vectors. Coherence peaks at 12 topics (0.8341).
Silhouette peaks at 16 (0.0207), only 0.0024 above the 12-topic score.
We keep 12 after inspecting the top terms and representative development
rulings. The selected model also transforms
the held-out summaries for the yearly plot. [Topic results](results/topics/topics.json)
give both scores for every candidate and, for each selected topic, a
name, interpretation, eight terms and three linked rulings. The
[prevalence plot](report/figures/civil_topics.pdf) shows mean normalised
topic weight per year. The final year ends in October.

`make topics` first runs `scripts/topics/lda.py`, which fits LDA on word
counts with the same vocabulary, numbers of topics, top terms and `c_v` code,
for the LDA column of the topic-selection table
([results](results/topics/lda.json)). NMF has the higher mean `c_v` for every
number of topics.

### Optional: checking our `c_v` against gensim

```bash
make check-cv    # or, by hand:
python scripts/topics/check_cv_gensim.py export                       # project environment
conda run -n gensim-check python scripts/topics/check_cv_gensim.py check
```

`c_v` is computed by our own code in `topics.py`. This check compares it with
gensim's `CoherenceModel`, on the same tokens and top terms. gensim has no
build for Python 3.14, so it needs a separate environment
(`requirements-gensim.txt`, Python 3.12); it is not part of `make results`.
With exact window counts gensim gives our values (largest difference
5e-10 over 53 topics). gensim 4.4.0 as released gives lower values (0.811
instead of 0.834 for the 12 NMF topics): when its window slides, it marks the
word that leaves the window as absent even if the same word occurs again
inside it. [Results](results/topics/cv_gensim.json).

### Naming the topics (RQ2)

```bash
python scripts/topics/naming.py sheets --namers <a> <b>    # one blank sheet per namer
python scripts/topics/naming.py compare --namers <a> <b>   # the two names side by side
python scripts/topics/naming.py score                      # make naming
```

The human half of the RQ2 criterion: two group members name the 12 topics
independently, and at least 70% of the topics should get the same name.
`sheets` writes `annotation/topics/naming_<namer>.csv` with the eight terms
and three representative rulings of each topic, but not the names in
`topics.json`; a sheet with names is never overwritten. The namers follow
[the guidelines](annotation/topics/guidelines.md) and fill in the `name`
column. `compare` writes `annotation/topics/comparison.csv`, where the `same`
column (1 or 0) is filled in with the rule of section 4 of the guidelines;
for our topics this was done with an AI assistant, and the reason for each
decision is in the `note` column. `score` writes
[the result](results/topics/naming.json): 7 of 12 topics (58%).

## Citation, date and amount extraction

```bash
python scripts/extraction/extract.py --text "art. 410.º, n.º 2, al. c), do CPP"
python scripts/extraction/extract.py --ruling 6d54fee105aa031e80258e99003732a1
python scripts/extraction/extract.py --corpus
python scripts/extraction/extract.py --evaluate
```

The corpus command writes distinct canonical articles, ISO dates and decimal
EUR amounts separately for each summary and full text to
`dataset/raw/extraction/rulings.jsonl`. The evaluation command uses the exact
summary and sampled passage seen by annotators. It merges the two gold files
using recorded adjudications, excludes the pilot and scores Portuguese
provisions at article and full-citation level. [Extraction results](results/extraction/extraction.json)
include micro-precision, recall and document-bootstrap intervals. Per-part
predictions are available locally in `dataset/raw/extraction/sample.json`.
Dates and amounts have no manual gold labels in this sample.

## Similar rulings

```bash
python scripts/similarity/similarity.py --query dc6e6d60d353b5c480258d9d0070c628 -k 5
python scripts/similarity/similarity.py --prepare
python scripts/similarity/similarity.py --evaluate annotation/similarity/judged.csv
```

The search demo ranks earlier development rulings from different proceedings
using cosine similarity of TF-IDF summary unigrams and bigrams.
The [judging sheet](annotation/similarity/queries.csv) freezes five results for
each of 20 seeded test queries. They are judged by the four group members
following the [guidelines](annotation/similarity/guidelines.md):

```bash
python scripts/similarity/judging.py sheets     # one page per judge in dataset/raw/similarity/
python scripts/similarity/judging.py collect    # judgements/*.csv -> annotation/similarity/judged.csv
python scripts/similarity/judging.py tiebreak   # deciding vote where two judges disagree
python scripts/similarity/similarity.py --evaluate annotation/similarity/judged.csv
```

Each judge gets five queries plus the first query of the next judge's block, so
four queries (20 pairs) are judged twice. The pages show the five results in a
shuffled order without their scores, save the answers in the browser and
download them as `judgements_<judge>.csv`, which goes into
`annotation/similarity/judgements/`. The pages hold ruling texts and are not in
git; the CSVs hold only IDs. A result is relevant (`1`) if it decides the same
legal question as the query; a shared area of law alone is insufficient. The
scorer requires every pair, takes the majority where ratings overlap, refuses
ties until a deciding vote is cast in the `tiebreak` round (by another
judge or, when none is left, by one of the tied judges; the number of these
is recorded), and writes the per-query and mean precision@5,
its 95% bootstrap interval over queries and Cohen's kappa on the pairs judged
twice to `results/similarity/precision_at_5.json`. `make similarity` runs the
last command: mean precision@5 0.61 (95% interval 0.46-0.76), Cohen's kappa
0.15.

## Computational cost

```bash
python scripts/cost.py              # every stage
python scripts/cost.py similarity   # one stage
```

Runs the topics, the extraction (gold sample and whole corpus) and the
similarity search (top 5 for every test ruling), each in its own process, and
records wall-clock time and peak memory in `results/cost/cost.json` and
`report/generated/tab_cost.tex`. The classification measures its own cost in
`results/classification/test.json`.

## Demo

```bash
python scripts/demo.py --prepare     # once, offline, a few minutes: models on the development rulings
python scripts/demo.py --check       # optional: same test confusion matrix as the paper
python scripts/demo.py "https://www.dgsi.pt/jtrp.nsf/<view>/<id>?OpenDocument"   # page in the browser
python scripts/demo_terminal.py "https://www.dgsi.pt/jtrp.nsf/<view>/<id>?OpenDocument"   # same in the terminal
python scripts/demo.py --file ruling.html                      # a saved ruling page, without network
python scripts/demo.py --id 78655a342c2f298080258d9500371f9b   # a known failure (labour predicted as civil)
```

The demo runs the whole pipeline on one ruling: cleaning, the predicted area of
law with the terms behind it, the topics of a civil ruling, cited provisions,
dates and amounts, and the five most similar earlier rulings. Each step shows
its evaluation result from `results/`. `--prepare` fits the chosen classifier,
the topic model and the search index on the development rulings only and
stops if the topics differ from `results/topics/topics.json`. The models
(`dataset/raw/models/demo.joblib`) and the pages (`dataset/raw/demo/`) hold
ruling texts and are not committed. `demo_terminal.py` takes the same options
except `--prepare` and `--check`; `--no-color` gives plain text.

### Examples for the presentation

| Case | What it shows | Command |
|---|---|---|
| Success (civil, test set) | `3653/24.0T8LRA.P1`, review of the factual findings: predicted civil with a wide margin (2.23), its main topic is *Review of factual findings*, 7 provisions in the summary, and all five similar rulings were judged relevant (top cosine 0.36) | `python scripts/demo.py --id 4e0c6d9980846e4780258e040038fdaa` |
| Failure (labour, test set) | `17873/24.4T8PRT.P1`, a trade-union election: predicted civil with a small margin (0.52), because the question is one of civil law; the union's statutes appear as an unknown act (`?:80`); the similar rulings are unrelated (cosine below 0.1) | `python scripts/demo.py --id 78655a342c2f298080258d9500371f9b` |
| New ruling (outside the corpus) | `554/23.3GAPFR-I-A.P1`, decided 2026-11-27, after our snapshot: the destination of objects seized in a criminal case. Predicted criminal (margin 1.67, from *CPP*, *Penal*, *arguido*), 6 provisions in the summary (CPP 178/7, 178/8, 374/3/c, ...), and the most similar earlier ruling decides the same question; the others are weaker. Needs the internet | `python scripts/demo.py "https://www.dgsi.pt/jtrp.nsf/56a6e7121657f91e80257cda00381fdf/bc8352c3e8390bca80258ec10041a3c8?OpenDocument"` |

Replace `demo.py` with `demo_terminal.py` for the terminal version.

## Zipf's law

```bash
python scripts/data/zipf.py                   # offline, ~2 min, ~5.5 GB of RAM
```

Counts the words (lower case, letters only) of the cleaned summaries and full
texts, fits the slope of frequency against rank on a log-log scale (ranks
10 to 10,000) and lists the most frequent words. It writes `results/corpus/zipf.json`
and the plot `report/figures/zipf.pdf`. Needs `matplotlib` (see
`requirements.txt`).

## Output

Inside `dataset/`:

| File | Content | In git? |
|---|---|---|
| `jtrp_index.csv` | id, date, case number, URL and content fingerprint of every ruling | yes |
| `raw/jtrp/html/` | the downloaded pages (cache) | no |
| `jtrp.json` | list of rulings, all fields parsed (indented JSON) | no |
| `jtrp_labels.csv` | id, area-of-law label and how it was found (see `scripts/data/labels.py`) | yes |
| `jtrp_split.csv` | id, `dev` or `test`, proceedings number (see `scripts/data/split.py`) | yes |
| `raw/annotation/` | summary and passage of each sampled ruling, for the annotators | no |
| `raw/cache/` | cleaned labelled rulings and spaCy lemmas, reused by `preprocess.py` and `classify.py` | no |
| `raw/embeddings/` | sentence embeddings of the summaries and of the first 1,000 words | no |
| `raw/models/area_best.joblib` | the fitted classifier chosen by `classify.py cv` (written by `test`) | no |
| `raw/errors_with_text.csv` | misclassified rulings with the start of their summary, for the error analysis | no |

Inside `annotation/` (all in git):

| File | Content |
|---|---|
| `citations/jtrp_sample.csv` | order, id, label and set (`double`, `single`, `pilot`) of the annotation sample (see `scripts/annotation/annotation_sample.py`) |
| `citations/guidelines.md` | how to annotate cited provisions |
| `citations/gold_<name>.csv` | one annotator's citations per ruling and part |
| `citations/adjudication.csv`, `adjudication_pilot.csv` | disagreements and the decision taken (`keep` or `drop`) |
| `similarity/queries.csv` | the 20 frozen queries and their top five results, to judge |
| `similarity/judgements/judgements_<judge>[_tiebreak].csv` | one judge's relevance judgements, and deciding votes |
| `similarity/judged.csv` | all judgements merged by `judging.py collect` |
| `similarity/guidelines.md` | how to judge relevance |
| `topics/guidelines.md` | how to name the topics and compare the names |
| `topics/naming_<namer>.csv` | one namer's names for the 12 topics |
| `topics/comparison.csv` | the two names side by side, `same` (1 or 0) and the reason |

Fields of each ruling in `jtrp.json`: `id`, `database`, `url`, `case_number`,
`conventional_number`, `judge_rapporteur`, `descriptors` (list),
`document_number`, `decision_date` (ISO), `vote`, `has_full_text`, `privacy`,
`procedural_type`, `decision`, `notes` (court section, e.g. "1ª SECÇÃO"),
`subject_area`, `summary`, `complaints`, `full_text`.

## Other options

| Command | What it does |
|---|---|
| `python scripts/data/scrape_dgsi.py --limit 20` | quick test with the 20 most recent rulings of the index |
| `python scripts/data/scrape_dgsi.py --parse-only` | rebuild `jtrp.json` from the cache, no network |
| `python scripts/data/scrape_dgsi.py --reindex` | search dgsi.pt again and start a **new** snapshot (overwrites the index) |
| `python scripts/data/scrape_dgsi.py --date-from 2024-01-01` | restrict the date range |
| `python scripts/data/scrape_dgsi.py --delay 2` | wait longer between requests |

Run `python scripts/data/scrape_dgsi.py -h` for the full list.
