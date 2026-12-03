# Text Mining on Portuguese Case Law

Area-of-law classification, topic modelling, extraction of cited legal
provisions and similar-ruling search on the rulings of the **Porto Court of
Appeal** (*Tribunal da Relação do Porto*, [dgsi.pt](https://www.dgsi.pt)),
2022–2026.

Group project for *Introdução à Inteligência Artificial* (Universidade do
Minho, 2026/2027), Option 6: Portuguese case law. The paper (LNCS) is in
[`report/`](report/main.tex); build it with `make paper`.

> **Research question.** Can a law firm automatically triage newly published
> rulings of the Porto Court of Appeal, assigning each one its area of law,
> extracting the legal provisions it cites and retrieving the most similar
> earlier rulings accurately enough to replace a first manual reading, and is
> the official summary enough for this, or is the full text needed?

**Contents:**
[Results](#results-at-a-glance) ·
[Pipeline](#pipeline) ·
[Quick start](#quick-start) ·
[Demo](#demo) ·
[Repository layout](#repository-layout) ·
[Step by step](#step-by-step) ·
[Data and ethics](#data-and-ethics) ·
[Files](#files-reference) ·
[Authors](#authors)

---

## Results at a glance

Success criteria were fixed before any experiment (Table 1 of the paper).

| | Task | Method | Result | Target | Answer |
|---|---|---|---|---|---|
| RQ1 | Area of law (civil, criminal, labour) | TF-IDF + linear SVM, full text | macro-F1 **0.992** (0.985–0.997) on the 2026 test set | ≥ 0.80, no class < 0.60 | Yes |
| RQ2 | Topics in civil law | NMF, 12 topics | c_v **0.83**; same name for 7 of 12 topics | c_v ≥ 0.50; ≥ 70% same name | Partly |
| RQ3 | Cited provisions | rules + dictionary | precision **0.915**, recall **0.896** (100 rulings) | ≥ 0.90 / ≥ 0.80 | Yes |
| RQ4 | Similar earlier rulings | TF-IDF cosine on summaries | precision@5 **0.61** (0.46–0.76) | ≥ 0.6 | Partly |
| RQ5 | Summary vs. full text | same classifier | summary loses **0.043** macro-F1 | within 0.02 | Full text needed |

Everything runs on a CPU, with no paid service: a new ruling goes through the
whole pipeline in about 45 ms.

---

## Pipeline

![Pipeline of the project](report/figures/pipeline-diagram.svg)

The scraper downloads the rulings from dgsi.pt into `jtrp.json`; `labels.py`
gives each one its area of law from the court section, and `split.py` splits
them by time (development 2022–2025, test 2026). `clean_text.py` removes what
would give the label away (header, signatures, case numbers, sections, judges).
From there, four independent tasks answer RQ1–RQ4: `classify.py` (area of law,
on the texts tokenised by `preprocess.py`), `topics.py` (NMF topics of the
civil summaries, with `lda.py` for comparison), `extract.py` (cited articles,
read from the original text) and `similarity.py` (similar earlier rulings).
The topic names, the gold citations and the relevance judgements, all made by
hand, are used to evaluate them. Every metric, table and figure goes to
`results/` and `report/`, and `demo.py` runs the whole pipeline on a new
ruling.

---

## Quick start

Tested with Python 3.14.7 (the test-set run; the cross-validation in the paper
ran on Python 3.13.7).

```bash
make setup      # pinned packages (requirements.txt), NLTK data, spaCy model
make table      # rebuilds the corpus and reproduces the main results table
make results    # every other result of the paper (~15 min)
make paper      # report/main.pdf
make help       # every command
```

`make table` runs, in order, the scraper (only if `dataset/jtrp.json` is
missing), the labels, the frozen split, the cross-validation and the test-set
evaluation, and writes `report/generated/tab_classification.tex`. Without the
corpus download it takes 56 min on an Apple M1 Pro (about 3 h on one of our
Windows laptops).

Seeds are fixed (42) and versions pinned, so `git diff results/ report/generated/`
afterwards should show only timestamps, run times and hardware (the TF-IDF test
results were identical in all three of our runs). Use another interpreter with
`make table PY=/path/to/python`; every target first checks that the packages
import.

`make results` does not rerun the inter-annotator agreement (see
[Annotation](#5-extraction-rq3)) or the computational cost (it depends on the
computer).

---

## Demo

The demo runs the whole pipeline on **one ruling**: cleaning, predicted area of
law (with the words behind it), topics of a civil ruling, cited provisions,
dates and amounts, and the five most similar earlier rulings. Each step shows
how reliable it was in the evaluation.

```bash
python scripts/demo.py --prepare     # once, offline, ~5 min: models on the development rulings
python scripts/demo.py --check       # optional: same test confusion matrix as the paper

python scripts/demo.py "<dgsi.pt link>"            # page in the browser
python scripts/demo_terminal.py "<dgsi.pt link>"   # same, in the terminal
```

A ruling can also be given as `--id <id>` (a ruling of the corpus) or
`--file ruling.html` (a saved dgsi.pt page, without network). Options: `-k 10`
for more similar rulings, `--no-open` (browser version) and `--no-color`
(terminal version). `--prepare` fits the chosen classifier, the topic model and
the search index on the development rulings only, and stops if the topics
differ from `results/topics/topics.json`.

### Examples for the demo

| Case | What it shows | Command |
|---|---|---|
| **Success** (civil, test set) | `3653/24.0T8LRA.P1`, review of the factual findings: predicted civil with a wide margin (2.23), main topic *Review of factual findings*, 7 provisions in the summary, all five similar rulings judged relevant | `python scripts/demo.py --id 4e0c6d9980846e4780258e040038fdaa` |
| **Failure** (labour, test set) | `17873/24.4T8PRT.P1`, a trade-union election: predicted civil with a small margin (0.52), because the question is one of civil law; the union's statutes appear as an unknown act (`?:80`); the similar rulings are unrelated (cosine below 0.1) | `python scripts/demo.py --id 78655a342c2f298080258d9500371f9b` |
| **New ruling** (outside the corpus) | `554/23.3GAPFR-I-A.P1`, decided 2026-11-27: objects seized in a criminal case. Predicted criminal (margin 1.67), 6 provisions in the summary, and the most similar earlier ruling decides the same question | `python scripts/demo.py "https://www.dgsi.pt/jtrp.nsf/56a6e7121657f91e80257cda00381fdf/bc8352c3e8390bca80258ec10041a3c8?OpenDocument"` |

Replace `demo.py` with `demo_terminal.py` for the terminal version. The URL
needs the internet: save the page beforehand (Ctrl+S) and use `--file` as a
backup. The models (`dataset/raw/models/demo.joblib`) and the pages
(`dataset/raw/demo/`) hold ruling texts and are not committed.

---

## Repository layout

```
project-IIA/
├── Makefile                    one command per stage (make help)
├── requirements.txt            pinned versions
├── requirements-gensim.txt     optional c_v check (Python 3.12)
│
├── scripts/                    the code, one folder per stage
│   ├── paths.py                every file and folder the scripts use
│   ├── data/                   scrape_dgsi, labels, split, corpus_stats, zipf
│   ├── text/                   clean_text, preprocess, rulings, term_contexts
│   ├── classification/         classify, per_class_ci, error_texts
│   ├── topics/                 topics, lda, check_cv_gensim, naming
│   ├── annotation/             annotation_sample, agreement
│   ├── extraction/             entities (rules), extract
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
│   ├── extraction/             precision and recall
│   ├── similarity/             precision@5 and agreement
│   └── cost/                   time and memory per stage
│
└── report/                     the paper (LNCS, LaTeX)
    ├── main.tex
    ├── generated/              tables written by the scripts
    └── figures/                figures written by the scripts, and the pipeline diagram
```

---

## Step by step

Each stage in the order of the pipeline. All commands run from the repository
root; times and memory are for the whole corpus. Click a stage's details for
the full description.

### 1. Corpus

```bash
python scripts/data/scrape_dgsi.py      # ~10k rulings, ~3 h at 1 request/s
python scripts/data/corpus_stats.py     # offline, ~15 s: every number about the corpus
python scripts/data/zipf.py             # offline, ~2 min: Zipf's law (Fig. 1)
```

The scraper downloads exactly the rulings listed in `dataset/jtrp_index.csv`
(9,579 rulings decided between 2022-01-01 and 2026-10-31) and parses them into
`dataset/jtrp.json`.

<details>
<summary>Details: rebuilding the snapshot, statistics, Zipf's law, scraper options</summary>

Because `dataset/jtrp_index.csv` is in the repository, the script does **not**
search dgsi.pt again: rulings published or reclassified after our snapshot do
not change the corpus. Each row of the index has a `sha256` fingerprint of the
ruling's content as we downloaded it. After rebuilding, the script compares
every ruling with its fingerprint and prints either

    parse: all rulings with a fingerprint match the snapshot

or the ids of the rulings edited on dgsi.pt since the snapshot. Rulings removed
from dgsi.pt are reported as failed downloads. The download can be interrupted
at any time: rerunning the same command only fetches the pages still missing.

| Option | What it does |
|---|---|
| `--limit 20` | quick test with the 20 most recent rulings of the index |
| `--parse-only` | rebuild `jtrp.json` from the cache, no network |
| `--reindex` | search dgsi.pt again and start a **new** snapshot (overwrites the index) |
| `--date-from 2024-01-01` | restrict the date range |
| `--delay 2` | wait longer between requests |

`corpus_stats.py` (~5.5 GB of RAM) writes `results/corpus/corpus_stats.json`:
rulings per year, duplicates removed, missing full texts, summary and full-text
lengths, descriptors, court sections, and the duplicate rate of the earlier
Apify export (only if `dataset/jtrp_results.json.bak` is present).

`zipf.py` counts the words (lower case, letters only) of the cleaned summaries
and full texts, fits the slope of frequency against rank on a log-log scale
(ranks 10 to 10,000) and lists the most frequent words. It writes
`results/corpus/zipf.json` and `report/figures/zipf.pdf`.

</details>

### 2. Labels and development/test split

```bash
python scripts/data/labels.py           # offline, ~15 s
python scripts/data/split.py            # offline, ~10 s
```

`labels.py` derives the area of law (civil, criminal, labour) from the court
section and writes `dataset/jtrp_labels.csv`. `split.py` puts the rulings of
2026 in the test set and the rest in the development set, keeping all rulings
of the same proceedings on one side, and writes `dataset/jtrp_split.csv`.

<details>
<summary>Details</summary>

`labels.py` also writes `results/corpus/labels.json` (distribution, rules,
excluded rulings with the reason). `split.py` writes `results/corpus/split.json`
(rule, counts per side, label and year). The split is frozen: the test set is
used only for the final results, and the `group` column keeps proceedings
together in the cross-validation folds. Both scripts need ~5.5 GB of RAM.

</details>

### 3. Cleaning and pre-processing

```bash
python scripts/text/clean_text.py                    # offline, ~3 min: checks the cleaning
python -m nltk.downloader stopwords rslp             # once (make setup does it)
python -m spacy download pt_core_news_sm-3.8.0 --direct   # once (make setup does it)
python scripts/text/preprocess.py                    # offline, ~7 min: vocabulary per step (Table 2)
python scripts/text/preprocess.py --show 034ab5a7    # one ruling through every step
```

The full texts name the court section, the lower court, the case number and
the judges, which give the label away. `clean_text.py` cuts the header and the
signatures and masks these in the whole text; `preprocess.py` tokenises the
cleaned texts and measures each optional step.

<details>
<summary>Details</summary>

Other scripts import the cleaning:

```python
from text.clean_text import clean_full_text, clean_summary, judge_names_re

judges = judge_names_re(corpus)
text = clean_full_text(ruling["full_text"], judges)
```

Run on its own, `clean_text.py` writes `results/corpus/cleaning.json` (how often
each rule applies, leak words per label before and after cleaning, empty texts).

`preprocess.py` keeps `art.º`, `n.º`, `al.` and ordinals such as `483.º` as
single tokens, and measures the vocabulary of the development set after each
optional step: lower case, NLTK Portuguese stopwords, our list of legal
stopwords (`LEGAL_STOPWORDS`), and RSLP stemming or spaCy lemmas. It writes
`results/corpus/preprocessing.json` and `report/generated/tab_vocabulary.tex`.
The first run cleans every labelled ruling once and caches the result in
`dataset/raw/cache/`; the cache is rebuilt automatically when `clean_text.py`,
the labels or the split change, and `classify.py` reuses it.

</details>

### 4. Classification (RQ1, RQ5)

```bash
python scripts/classification/classify.py cv     # development set only, ~40 min
python scripts/classification/classify.py cv --embeddings sentence-transformers/paraphrase-multilingual-mpnet-base-v2   # 50 min to 3 h on a CPU
python scripts/classification/classify.py test   # the test set, ONCE, ~40 min
```

`cv` makes every choice on the development set by 5-fold cross-validation;
`test` evaluates the chosen configurations once on the 2026 test set. The fields
`procedural_type`, `descriptors`, `case_number`, `judge_rapporteur` and `notes`
are never used, as they give the label away.

<details>
<summary>Details: cross-validation, test set, error analysis, per-class intervals</summary>

`cv` uses stratified folds that keep each proceedings in one fold (seed 42). It
chooses the pre-processing pipeline; the input (summary, first 1,000 words of
the full text, full text), the representation (TF-IDF of words, of words and
bigrams, of character n-grams, and optionally sentence embeddings) and the
classifier (majority class, Complement Naive Bayes, logistic regression, linear
SVM) with its hyperparameters; and runs an ablation of the best configuration.
It writes `results/classification/` (`cv.json`, `cv_results.csv`,
`ablation.csv`, folds and out-of-fold predictions) and the tables
`tab_cv_preprocessing.tex` and `tab_ablation.tex` in `report/generated/`.
`cv.json` also lists the 20 most informative terms per area, to check that no
section or judge name gives the label away.

`test` refits the configurations chosen by `cv` on the whole development set
and evaluates them once: macro-F1 with a 95% bootstrap interval, per-class
precision, recall and F1, the confusion matrix (`report/figures/confusion.pdf`),
training and inference time and peak memory. It writes
`results/classification/test.json`, the misclassified rulings (`errors.csv`, ids
only) and `report/generated/tab_classification.tex`. It refuses to run a second
time; `--force` overrides this, and the paper must then say so.

```bash
python scripts/text/term_contexts.py Fim Adjunto parecer   # development set only
python scripts/classification/error_texts.py               # texts of the 36 errors, for reading
python scripts/classification/per_class_ci.py              # seconds, no corpus needed
```

`term_contexts.py` shows, for each word, the share of development rulings of
each area that contain it and a few passages around it, to tell legal content
from a court's writing habits. `error_texts.py` writes the misclassified
rulings with their metadata and text to `dataset/raw/` (not in git), for the
error analysis. `per_class_ci.py` adds 95% intervals for per-class precision
and recall without touching the test set again: it rebuilds the test
predictions from the labels and `errors.csv`, checks that it reproduces the F1
intervals of `test`, and writes `results/classification/per_class_ci.json` and
`report/generated/tab_perclass_ci.tex`.

</details>

### 5. Extraction (RQ3)

```bash
python scripts/extraction/extract.py --evaluate     # precision and recall on the 100 annotated rulings
python scripts/extraction/extract.py --text "art. 410.º, n.º 2, al. c), do CPP"
python scripts/extraction/extract.py --ruling 6d54fee105aa031e80258e99003732a1
python scripts/extraction/extract.py --corpus       # every ruling, to dataset/raw/extraction/
```

Rules and a dictionary find the cited articles in the original text and
normalise them to a canonical form (e.g. `CPP:410/2/c`). They are evaluated
against 100 test rulings annotated by hand.

<details>
<summary>Details: the annotation sample, inter-annotator agreement, evaluation</summary>

```bash
python scripts/annotation/annotation_sample.py                          # offline, ~10 s
python scripts/annotation/agreement.py --annotators <a> <b>             # offline, ~1 s
python scripts/annotation/agreement.py --annotators <a> <b> --set pilot # the five pilot rulings
```

`annotation_sample.py` draws 100 rulings of the test set (in proportion to the
labels, seed 42), the first 20 of them for two annotators, plus five pilot
rulings of the development set. Each ruling is annotated on its summary and on
a passage of the full text (`annotation_passage`, which the extractor imports).
It writes `annotation/citations/jtrp_sample.csv`,
`results/annotation/annotation_sample.json` and one text file per ruling for
the annotators in `dataset/raw/annotation/` (not in git). The sample is frozen.
How to annotate: [`annotation/citations/guidelines.md`](annotation/citations/guidelines.md).

`agreement.py` compares `gold_<a>.csv` and `gold_<b>.csv` on the 20 rulings
annotated by both: Cohen's kappa on whether each part cites a provision, and the
positive specific agreement on the cited provisions (articles, and with number
and letter), with 95% bootstrap intervals. It writes
`results/annotation/agreement.json` and `annotation/citations/adjudication.csv`,
one row per provision written by only one annotator, for the annotators to
decide together (`keep` or `drop`); a file with decisions is never overwritten.
The committed `agreement*.json` were measured on 17 Nov, before the
adjudication. The gold files were corrected afterwards, so a rerun measures
agreement after discussion (higher), not the independent agreement reported in
the paper; `make results` does not rerun it.

`extract.py --evaluate` uses the exact summary and passage seen by the
annotators, merges the two gold files using the recorded adjudications,
excludes the pilot and scores Portuguese provisions at article and
full-citation level: micro precision and recall with intervals over rulings, in
[`results/extraction/extraction.json`](results/extraction/extraction.json).
Per-part predictions are kept locally in `dataset/raw/extraction/sample.json`.
`--corpus` also writes ISO dates and euro amounts; these have no manual gold
labels.

</details>

### 6. Topics (RQ2)

```bash
python scripts/topics/topics.py     # make topics also runs lda.py first
python scripts/topics/lda.py
```

NMF on TF-IDF of the cleaned civil summaries, for 5, 8, 12 and 16 topics.
Coherence (c_v) peaks at 12 topics (0.834); silhouette peaks at 16, only 0.0024
higher, so we keep 12. LDA, with the same vocabulary, numbers of topics, top
terms and c_v code, has a lower c_v for every number of topics.

<details>
<summary>Details: outputs, naming the topics, checking c_v against gensim</summary>

[`results/topics/topics.json`](results/topics/topics.json) gives c_v and
silhouette for every candidate and, for each selected topic, a name,
interpretation, eight terms and three linked rulings. The
[prevalence plot](report/figures/civil_topics.pdf) shows the mean normalised
topic weight per year (2026 ends in October). LDA results:
[`results/topics/lda.json`](results/topics/lda.json).

**Naming the topics.** The human half of the RQ2 criterion: two group members
name the 12 topics independently, and at least 70% should get the same name.

```bash
python scripts/topics/naming.py sheets --namers <a> <b>    # one blank sheet per namer
python scripts/topics/naming.py compare --namers <a> <b>   # the two names side by side
python scripts/topics/naming.py score                      # make naming
```

`sheets` writes `annotation/topics/naming_<namer>.csv` with the eight terms and
three representative rulings of each topic, but not our names; a sheet with
names is never overwritten. The namers follow
[the guidelines](annotation/topics/guidelines.md). `compare` writes
`annotation/topics/comparison.csv`, where `same` (1 or 0) is filled in with the
rule of section 4 of the guidelines; for our topics this was done with an AI
assistant, with the reason for each decision in `note`. `score` writes
[`results/topics/naming.json`](results/topics/naming.json): 7 of 12 (58%).

**Optional: checking our c_v against gensim.**

```bash
make check-cv    # or, by hand:
python scripts/topics/check_cv_gensim.py export                       # project environment
conda run -n gensim-check python scripts/topics/check_cv_gensim.py check
```

c_v is computed by our own code in `topics.py`. This check compares it with
gensim's `CoherenceModel` on the same tokens and top terms. gensim has no build
for Python 3.14, so it needs a separate environment
(`requirements-gensim.txt`, Python 3.12); it is not part of `make results`.
With exact window counts gensim gives our values (largest difference 5e-10 over
53 topics). gensim 4.4.0 as released gives lower values (0.811 instead of 0.834
for the 12 NMF topics): when its window slides, it marks the word that leaves
the window as absent even if the same word occurs again inside it.
[Results](results/topics/cv_gensim.json).

</details>

### 7. Similarity (RQ4)

```bash
python scripts/similarity/similarity.py --query dc6e6d60d353b5c480258d9d0070c628 -k 5
python scripts/similarity/similarity.py --evaluate annotation/similarity/judged.csv   # make similarity
```

Cosine similarity of TF-IDF unigrams and bigrams of the cleaned summaries,
keeping only earlier development rulings from other proceedings. Evaluated on
20 test queries judged by the four group members: precision@5 0.61 (95%
interval 0.46–0.76), Cohen's kappa 0.15.

<details>
<summary>Details: the judging sheet and the judgements</summary>

```bash
python scripts/similarity/similarity.py --prepare  # freeze the judging sheet (20 queries, top 5)
python scripts/similarity/judging.py sheets        # one page per judge in dataset/raw/similarity/
python scripts/similarity/judging.py collect       # judgements/*.csv -> annotation/similarity/judged.csv
python scripts/similarity/judging.py tiebreak      # deciding vote where two judges disagree
```

The [judging sheet](annotation/similarity/queries.csv) freezes five results for
each of 20 seeded test queries. Each judge gets five queries plus the first
query of the next judge's block, so four queries (20 pairs) are judged twice.
The pages show the five results in a shuffled order without their scores, save
the answers in the browser and download them as `judgements_<judge>.csv`, which
goes into `annotation/similarity/judgements/`. The pages hold ruling texts and
are not in git; the CSVs hold only IDs. A result is relevant (`1`) if it
decides the same legal question as the query; a shared area of law is not
enough ([guidelines](annotation/similarity/guidelines.md)).

The scorer requires every pair, takes the majority where ratings overlap, and
refuses ties until a deciding vote is cast in the `tiebreak` round (by another
judge or, when none is left, by one of the tied judges; the number of these is
recorded). It writes the per-query and mean precision@5, its 95% bootstrap
interval over queries and Cohen's kappa on the pairs judged twice to
[`results/similarity/precision_at_5.json`](results/similarity/precision_at_5.json).

</details>

### 8. Computational cost

```bash
python scripts/cost.py              # every stage
python scripts/cost.py similarity   # one stage
```

Runs the topics, the extraction (gold sample and whole corpus) and the
similarity search (top 5 for every test ruling), each in its own process, and
records wall-clock time and peak memory in `results/cost/cost.json` and
`report/generated/tab_cost.tex`. The classification measures its own cost in
`results/classification/test.json`. Not part of `make results`: the values
depend on the computer.

---

## Data and ethics

The corpus comes from the Legal and Documentary Databases of the Portuguese
Ministry of Justice ([dgsi.pt](https://www.dgsi.pt)): rulings of the Porto Court
of Appeal (`jtrp`) decided between 2022-01-01 and 2026-10-31, with metadata,
summary (*Sumário*) and full text (*Texto Integral*).

The raw data is **not** redistributed in this repository (database right,
GDPR: the rulings are pseudonymised but can still allow re-identification).
The repository holds only `dataset/jtrp_index.csv`, the list of the exact
rulings used with a content fingerprint, and the scraper that downloads them
again. Everything that contains ruling texts (`dataset/raw/`,
`dataset/jtrp.json`, the judging and demo pages) stays local; the files of
misclassified rulings and judgements in git hold only identifiers. See Section 8
of the paper for the legal analysis and the risk level under the AI Act.

---

## Files reference

Inside `dataset/`:

| File | Content | In git? |
|---|---|---|
| `jtrp_index.csv` | id, date, case number, URL and content fingerprint of every ruling | yes |
| `jtrp_labels.csv` | id, area-of-law label and how it was found | yes |
| `jtrp_split.csv` | id, `dev` or `test`, proceedings number | yes |
| `jtrp.json` | list of rulings, all fields parsed | no |
| `raw/jtrp/html/` | the downloaded pages (cache) | no |
| `raw/annotation/` | summary and passage of each sampled ruling, for the annotators | no |
| `raw/cache/` | cleaned labelled rulings and spaCy lemmas, reused by `preprocess.py` and `classify.py` | no |
| `raw/embeddings/` | sentence embeddings of the summaries and of the first 1,000 words | no |
| `raw/models/` | the fitted classifier (`area_best.joblib`) and the demo models (`demo.joblib`) | no |
| `raw/errors_for_analysis.csv` | misclassified rulings with their texts, for the error analysis | no |

Inside `annotation/` (all in git):

| File | Content |
|---|---|
| `citations/jtrp_sample.csv` | order, id, label and set (`double`, `single`, `pilot`) of the annotation sample |
| `citations/guidelines.md` | how to annotate cited provisions |
| `citations/gold_<name>.csv` | one annotator's citations per ruling and part |
| `citations/adjudication.csv`, `adjudication_pilot.csv` | disagreements and the decision taken (`keep` or `drop`) |
| `similarity/queries.csv` | the 20 frozen queries and their top five results, to judge |
| `similarity/guidelines.md` | how to judge relevance |
| `similarity/judgements/judgements_<judge>[_tiebreak].csv` | one judge's relevance judgements, and deciding votes |
| `similarity/judged.csv` | all judgements merged by `judging.py collect` |
| `topics/guidelines.md` | how to name the topics and compare the names |
| `topics/naming_<namer>.csv` | one namer's names for the 12 topics |
| `topics/comparison.csv` | the two names side by side, `same` (1 or 0) and the reason |

Fields of each ruling in `jtrp.json`: `id`, `database`, `url`, `case_number`,
`conventional_number`, `judge_rapporteur`, `descriptors` (list),
`document_number`, `decision_date` (ISO), `vote`, `has_full_text`, `privacy`,
`procedural_type`, `decision`, `notes` (court section, e.g. "1ª SECÇÃO"),
`subject_area`, `summary`, `complaints`, `full_text`.

---

## Authors

Universidade do Minho, Departamento de Informática.
Mestrado em Inteligência Artificial

- Diogo Miguel Pires Marques
- Flávia Alexandra Silva Araújo
- Ludgero Miguel Simões
- Matilda Lu Freiheit
