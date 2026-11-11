# project-IIA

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
python scripts/scrape_dgsi.py            # ~10k rulings, ~3 h at 1 request/s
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
python scripts/corpus_stats.py           # offline, ~15 s, ~5.5 GB of RAM
```

Prints and saves to `results/corpus_stats.json` every number about the corpus
used in the paper: rulings per year, duplicates removed, missing full texts,
summary and full-text lengths, descriptors, court sections, and the duplicate
rate of the earlier Apify export (only if `dataset/jtrp_results.json.bak` is
present).

## Area-of-law labels

```bash
python scripts/labels.py                 # offline, ~15 s, ~5.5 GB of RAM
```

Derives the label of every ruling (civil, criminal or labour) from its court
section and writes `dataset/jtrp_labels.csv` and `results/labels.json`
(distribution, rules, excluded rulings with the reason).

## Text cleaning

```bash
python scripts/clean_text.py             # offline, ~3 min, ~5.5 GB of RAM
```

The full texts name the court section, the lower court, the case number and
the judges, which give away the label. `scripts/clean_text.py` cuts the header
and the signatures and masks these in the whole text; other scripts import it:

```python
from clean_text import clean_full_text, clean_summary, judge_names_re

judges = judge_names_re(corpus)
text = clean_full_text(ruling["full_text"], judges)
```

Run on its own, it checks the cleaning on the corpus and writes
`results/cleaning.json` (how often each rule applies, leak words per label
before and after cleaning, empty texts).

## Development/test split

```bash
python scripts/split.py                  # offline, ~10 s, ~5.5 GB of RAM
```

Puts every ruling in the development set (`dev`) or the test set (`test`):
the test set holds the rulings of 2026, and all rulings of the same
proceedings stay on one side. It writes `dataset/jtrp_split.csv` and
`results/split.json` (rule, counts per side, label and year). The split is
frozen: use the test set only for the final results, and the `group` column
to keep proceedings together in cross-validation folds.

## Annotation sample

```bash
python scripts/annotation_sample.py      # offline, ~10 s, ~5.5 GB of RAM
```

Draws 100 rulings of the test set (in proportion to the labels, seed 42) for
the manual annotation of cited legal provisions, the first 20 of them for two
annotators, plus five pilot rulings of the development set. Each ruling is
annotated on its summary and on a passage of the full text
(`annotation_passage` in the script, which the extractor imports). It writes
`dataset/jtrp_annotation.csv`, `results/annotation_sample.json` and one text
file per ruling for the annotators in `dataset/raw/annotation/` (not in git).
The sample is frozen. How to annotate: `annotation/guidelines.md`.

## Inter-annotator agreement

```bash
python scripts/agreement.py --annotators <a> <b>                # offline, ~1 s
python scripts/agreement.py --annotators <a> <b> --set pilot    # the five pilot rulings
```

Compares `annotation/gold_<a>.csv` and `annotation/gold_<b>.csv` on the 20
rulings annotated by both: Cohen's kappa on whether each part cites a
provision, and the positive specific agreement on the cited provisions
(articles, and with number and letter), with 95% bootstrap intervals. It
writes `results/agreement.json` and `annotation/adjudication.csv`, one row per
provision written by only one annotator, for the annotators to decide
together (`keep` or `drop`, with a reason); a file with decisions is never
overwritten.

## Zipf's law

```bash
python scripts/zipf.py                   # offline, ~2 min, ~5.5 GB of RAM
```

Counts the words (lower case, letters only) of the cleaned summaries and full
texts, fits the slope of frequency against rank on a log-log scale (ranks
10 to 10,000) and lists the most frequent words. It writes `results/zipf.json`
and the plot `report/figures/zipf.pdf`. Needs `matplotlib` (see
`requirements.txt`).

## Output

Inside `dataset/`:

| File | Content | In git? |
|---|---|---|
| `jtrp_index.csv` | id, date, case number, URL and content fingerprint of every ruling | yes |
| `raw/jtrp/html/` | the downloaded pages (cache) | no |
| `jtrp.json` | list of rulings, all fields parsed (indented JSON) | no |
| `jtrp_labels.csv` | id, area-of-law label and how it was found (see `scripts/labels.py`) | yes |
| `jtrp_split.csv` | id, `dev` or `test`, proceedings number (see `scripts/split.py`) | yes |
| `jtrp_annotation.csv` | order, id, label and set (`double`, `single`, `pilot`) of the annotation sample (see `scripts/annotation_sample.py`) | yes |
| `raw/annotation/` | summary and passage of each sampled ruling, for the annotators | no |

Fields of each ruling in `jtrp.json`: `id`, `database`, `url`, `case_number`,
`conventional_number`, `judge_rapporteur`, `descriptors` (list),
`document_number`, `decision_date` (ISO), `vote`, `has_full_text`, `privacy`,
`procedural_type`, `decision`, `notes` (court section, e.g. "1ª SECÇÃO"),
`subject_area`, `summary`, `complaints`, `full_text`.

## Other options

| Command | What it does |
|---|---|
| `python scripts/scrape_dgsi.py --limit 20` | quick test with the 20 most recent rulings of the index |
| `python scripts/scrape_dgsi.py --parse-only` | rebuild `jtrp.json` from the cache, no network |
| `python scripts/scrape_dgsi.py --reindex` | search dgsi.pt again and start a **new** snapshot (overwrites the index) |
| `python scripts/scrape_dgsi.py --date-from 2024-01-01` | restrict the date range |
| `python scripts/scrape_dgsi.py --delay 2` | wait longer between requests |

Run `python scripts/scrape_dgsi.py -h` for the full list.
