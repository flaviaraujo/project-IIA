#!/usr/bin/env python3
"""Compute the corpus statistics reported in the Data section of the paper.

Every number about the corpus that appears in the paper should come from this
script, so that it can be traced back and recomputed. It reads only local
files (no network):

  dataset/jtrp_index.csv        the rulings selected by the scraper
  dataset/raw/jtrp/html/        the downloaded pages (for the snapshot dates)
  dataset/jtrp.json             the parsed corpus
  dataset/jtrp_results.json.bak the earlier Apify export (optional; only used
                                for the duplicate rate of that service)
  dataset/jtrp_labels.csv       the area-of-law labels (optional; see
                                scripts/data/labels.py)

and writes results/corpus/corpus_stats.json, plus a readable summary on screen.

Usage (from the repository root):

  python scripts/data/corpus_stats.py
  python scripts/data/corpus_stats.py --db-total 64375   # size of the TRP database
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import DATASET, RESULTS_CORPUS, ROOT

# Number of rulings in the whole TRP database, as shown on www.dgsi.pt on the
# snapshot date (November 2026). Used only to say what share of it we took.
DB_TOTAL_DEFAULT = 64375

# Input limit of BERT-type models such as BERTimbau, in subword tokens. A word
# is at least one token, so the share of texts above this many words is a
# lower bound of the texts such a model would truncate.
MODEL_MAX_TOKENS = 512


def describe(values: list[int]) -> dict:
    """Summary statistics of a list of lengths.

    Returns: a dict with n, min, 10th percentile, median, mean, 90th percentile, max and
      total (empty if there are no values).
    Called by: main(), to summarise the lengths of summaries and full texts, overall and
      per label.
    """
    if not values:
        return {}
    v = sorted(values)
    q = statistics.quantiles(v, n=10)          # deciles
    return {
        "n": len(v),
        "min": v[0],
        "p10": round(q[0]),
        "median": round(statistics.median(v)),
        "mean": round(statistics.fmean(v)),
        "p90": round(q[-1]),
        "max": v[-1],
        "total": sum(v),
    }


def n_words(text: str | None) -> int:
    """Whitespace tokens: a simple, tokeniser-independent length measure.

    Returns: the number of words (0 for a missing text).
    Called by: main(), to measure every summary and full text.
    """
    return len(text.split()) if text else 0


def main() -> None:
    """Compute every number about the corpus used in the paper and save it to
    results/corpus/corpus_stats.json.

    Reads the index, the corpus JSON and, if present, the earlier Apify export, and
    counts rulings per year, duplicates, missing texts, lengths, descriptors and court
    sections.
    Calls: n_words() to measure each text, and describe() to summarise the lengths.
    Called by: the command line (python scripts/data/corpus_stats.py, make stats).
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", default="jtrp")
    ap.add_argument("--dataset-dir", type=Path, default=DATASET)
    ap.add_argument("--out", type=Path, default=RESULTS_CORPUS / "corpus_stats.json")
    ap.add_argument("--db-total", type=int, default=DB_TOTAL_DEFAULT,
                    help=f"rulings in the whole database (default: {DB_TOTAL_DEFAULT})")
    args = ap.parse_args()

    ds = args.dataset_dir
    index_path = ds / f"{args.db}_index.csv"
    corpus_path = ds / f"{args.db}.json"
    html_dir = ds / "raw" / args.db / "html"
    apify_path = ds / f"{args.db}_results.json.bak"
    for p in (index_path, corpus_path):
        if not p.exists():
            sys.exit(f"{p} not found: run scripts/data/scrape_dgsi.py first")

    stats: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    # ---- 1. Index: what the scraper selected ------------------------------ #
    with index_path.open(newline="", encoding="utf-8") as f:
        index = list(csv.DictReader(f))
    dates = sorted(r["date"] for r in index)
    stats["index"] = {
        "rulings": len(index),
        "first_decision_date": dates[0],
        "last_decision_date": dates[-1],
        "with_fingerprint": sum(1 for r in index if r.get("sha256")),
    }

    # ---- 2. Snapshot: when the pages were downloaded ---------------------- #
    # Taken from the modification times of the cached pages. These are only
    # meaningful on the machine that ran the scraper (copying resets them).
    downloaded = [html_dir / f"{r['unid']}.html" for r in index]
    present = [p for p in downloaded if p.exists()]
    stats["snapshot"] = {"pages_downloaded": len(present),
                         "pages_missing": len(downloaded) - len(present)}
    if present:
        times = sorted(datetime.fromtimestamp(p.stat().st_mtime) for p in present)
        stats["snapshot"].update({
            "first_download": times[0].isoformat(timespec="minutes"),
            "last_download": times[-1].isoformat(timespec="minutes"),
            "note": "local modification times of the cached pages",
        })

    # ---- 3. Corpus: the parsed rulings ------------------------------------ #
    print(f"loading {corpus_path} ...", file=sys.stderr)
    with corpus_path.open(encoding="utf-8") as f:
        corpus = json.load(f)

    summary_words = [n_words(r.get("summary")) for r in corpus]
    full_words = [n_words(r.get("full_text")) for r in corpus if r.get("full_text")]
    no_full = [r for r in corpus if not r.get("full_text")]
    years = Counter(r["decision_date"][:4] for r in corpus)
    descriptors = Counter(d for r in corpus for d in r.get("descriptors", []))

    stats["corpus"] = {
        "rulings": len(corpus),
        # Pages that were downloaded but dropped because their document
        # number repeats that of an earlier ruling (see scrape_dgsi.parse_all).
        "duplicates_removed": len(present) - len(corpus),
        "share_of_database": round(len(corpus) / args.db_total, 4),
        "database_total": args.db_total,
        "without_full_text": len(no_full),
        # Full texts that dgsi.pt has in the "Reclamações" field by mistake;
        # the scraper moves them to full_text (see fix_misplaced_full_text).
        "full_text_recovered_from_complaints": sum(
            1 for r in corpus if r.get("full_text_source") == "complaints"),
        "without_full_text_but_flagged_S": sum(1 for r in no_full if r.get("has_full_text")),
        "without_summary": sum(1 for r in corpus if not r.get("summary")),
        "rulings_per_year": dict(sorted(years.items())),
        "summary_words": describe(summary_words),
        "full_text_words": describe(full_words),
        "distinct_judges": len({r.get("judge_rapporteur") for r in corpus}),
        "distinct_descriptors": len(descriptors),
        "descriptors_per_ruling": describe([len(r.get("descriptors", [])) for r in corpus]),
        "descriptors_used_once": sum(1 for c in descriptors.values() if c == 1),
        "top_descriptors": descriptors.most_common(20),
        "procedural_type": Counter(r.get("procedural_type", "") for r in corpus).most_common(),
        # Raw values of the court section field, before any normalisation into
        # area-of-law labels (that happens in a later step of the pipeline).
        "section_raw": Counter(r.get("notes", "") for r in corpus).most_common(),
        "vote": Counter(r.get("vote", "") for r in corpus).most_common(),
    }

    # ---- 4. Earlier Apify export (optional) ------------------------------- #
    if apify_path.exists():
        with apify_path.open(encoding="utf-8") as f:
            apify = json.load(f)
        unique = len({r["url"] for r in apify})
        stats["apify_export"] = {
            "file": apify_path.name,
            "rows": len(apify),
            "unique_urls": unique,
            "duplicates": len(apify) - unique,
            "duplicate_rate": round((len(apify) - unique) / len(apify), 4),
            "fields": sorted({k for r in apify for k in r}),
        }
    else:
        stats["apify_export"] = None

    # ---- 5. Labels: lengths per area of law ------------------------------- #
    # Counts per label and year are in results/corpus/labels.json (scripts/data/labels.py)
    # and are not repeated here. Lengths per label show whether length alone
    # would tell the classes apart, and how much a length limit cuts per class.
    labels_path = ds / f"{args.db}_labels.csv"
    if labels_path.exists():
        with labels_path.open(newline="", encoding="utf-8") as f:
            label_of = {row["id"]: row["label"] for row in csv.DictReader(f)}
        by_label: dict[str, list[dict]] = {}
        for r in corpus:
            if r["id"] in label_of:
                by_label.setdefault(label_of[r["id"]], []).append(r)
        if sum(len(v) for v in by_label.values()) != len(label_of):
            raise RuntimeError(f"{labels_path.name} has ids that are not in the corpus: "
                               "rerun scripts/data/labels.py on this corpus")
        per_label = {}
        for label, rulings in sorted(by_label.items()):
            summary = [n_words(r.get("summary")) for r in rulings]
            full = [n_words(r.get("full_text")) for r in rulings if r.get("full_text")]
            per_label[label] = {
                "rulings": len(rulings),
                "summary_words": describe(summary),
                "full_text_words": describe(full),
                "summary_over_max_tokens": round(
                    sum(n > MODEL_MAX_TOKENS for n in summary) / len(summary), 4),
                "full_text_over_max_tokens": round(
                    sum(n > MODEL_MAX_TOKENS for n in full) / len(full), 4),
            }
        stats["labels"] = {
            "file": labels_path.name,
            "rulings_with_label": len(label_of),
            "rulings_without_label": len(corpus) - len(label_of),
            "max_tokens": MODEL_MAX_TOKENS,
            "per_label": per_label,
        }
    else:
        stats["labels"] = None

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # ---- Readable summary -------------------------------------------------- #
    i, s, c, a = stats["index"], stats["snapshot"], stats["corpus"], stats["apify_export"]
    print(f"""
Index        {i['rulings']} rulings, decided {i['first_decision_date']} .. {i['last_decision_date']}
             {i['with_fingerprint']} with a content fingerprint
Snapshot     downloaded {s.get('first_download', '-')} .. {s.get('last_download', '-')}
             {s['pages_downloaded']} pages, {s['pages_missing']} missing
Corpus       {c['rulings']} rulings after removing {c['duplicates_removed']} duplicates
             = {100 * c['share_of_database']:.1f}% of the {c['database_total']} rulings in the database
             {c['without_full_text']} without full text ({c['full_text_recovered_from_complaints']} more recovered from the complaints field)
             {c['without_summary']} without summary
Per year     {', '.join(f'{y}: {n}' for y, n in c['rulings_per_year'].items())}
Summary      median {c['summary_words']['median']} words (p10 {c['summary_words']['p10']}, p90 {c['summary_words']['p90']}, max {c['summary_words']['max']})
Full text    median {c['full_text_words']['median']} words (p10 {c['full_text_words']['p10']}, p90 {c['full_text_words']['p90']}, max {c['full_text_words']['max']})
Metadata     {c['distinct_judges']} judges, {c['distinct_descriptors']} distinct descriptors ({c['descriptors_used_once']} used only once)""")
    if a:
        print(f"Apify        {a['rows']} rows, {a['unique_urls']} unique URLs -> "
              f"{a['duplicates']} duplicates ({100 * a['duplicate_rate']:.1f}%)")
    else:
        print(f"Apify        {apify_path.name} not found, skipped")
    lab = stats["labels"]
    if lab:
        print(f"Labels       {lab['rulings_with_label']} rulings with a label, "
              f"{lab['rulings_without_label']} without")
        for label, p in lab["per_label"].items():
            sw, fw = p["summary_words"], p["full_text_words"]
            print(f"  {label:<10} {p['rulings']}: summary median {sw['median']} "
                  f"({100 * p['summary_over_max_tokens']:.1f}% over {lab['max_tokens']} words), "
                  f"full text median {fw['median']} (p10 {fw['p10']}, p90 {fw['p90']}, "
                  f"{100 * p['full_text_over_max_tokens']:.1f}% over {lab['max_tokens']} words)")
    else:
        print(f"Labels       {labels_path.name} not found, skipped")
    print(f"\nwritten to {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}")


if __name__ == "__main__":
    main()
