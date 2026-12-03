#!/usr/bin/env python3
"""Select the rulings for the manual annotation of cited legal provisions.

The information extraction (cited articles, e.g. CC:483) is evaluated against
a gold standard annotated by hand (see annotation/citations/guidelines.md). A full text
cites dozens of articles, too many to annotate 100 rulings by hand, so each
ruling is annotated on two parts: its summary, and a passage of whole
paragraphs of the full text (at least PASSAGE_WORDS words) starting at a
random paragraph. Other scripts import the passage, so that the extractor
reads exactly the text that was annotated:

  from annotation.annotation_sample import annotation_passage

The 100 rulings come from the test set, because the extractor is developed on
the development set and the test set is not used before the end. They are
drawn per label in proportion to the test set; the first DOUBLE of them are
annotated by two people, for the inter-annotator agreement. A few pilot
rulings from the development set are used to try out the guidelines. It reads
only local files (no network):

  dataset/jtrp.json          the parsed corpus (see scripts/data/scrape_dgsi.py)
  dataset/jtrp_labels.csv    area-of-law labels (see scripts/data/labels.py)
  dataset/jtrp_split.csv     development/test split (see scripts/data/split.py)

and writes annotation/citations/jtrp_sample.csv (order, id, label, set; no text) and
results/annotation/annotation_sample.json, plus one text file per ruling for the
annotators in dataset/raw/annotation/ (not in the repository). Once the
sample file exists it is frozen: the script stops instead of drawing a
different sample.

Usage (from the repository root):

  python scripts/annotation/annotation_sample.py      # offline, ~10 s, ~5.5 GB of RAM
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import CITATIONS, DATASET, RESULTS_ANNOTATION, ROOT

SEED = 42
# The assignment asks for at least 100 annotated documents.
SAMPLE_SIZE = 100
# Annotated by two people for Cohen's kappa: about a fifth of the sample,
# enough disagreements to learn from, small enough for one afternoon.
DOUBLE = 20
# Pilot rulings to try out the guidelines before the main round; one of each
# minority class so that every citation style is seen once.
PILOT = {"civil": 3, "criminal": 1, "labour": 1}
# A full text cites about 5 articles per 1000 words (development set), so a
# passage of 500 words adds a few citations to the 1 or 2 of the summary.
PASSAGE_WORDS = 500
LABELS = ("civil", "criminal", "labour")
SETS = ("double", "single", "pilot")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def annotation_passage(ruling: dict) -> str:
    """Whole paragraphs of the full text, at least PASSAGE_WORDS words, or "".

    A paragraph is a non-empty line. The first paragraph is drawn with a
    seed made of SEED and the ruling id, so the passage depends only on the
    ruling, not on which other rulings are read. It is drawn among the
    paragraphs that still have PASSAGE_WORDS words up to the end of the
    text; a shorter text is taken whole.

    Called by: main(), to write the texts for the annotators, and extract.evaluate(), so
      the extractor reads exactly the passage that was annotated.
    """
    lines = [p for p in (ruling.get("full_text") or "").split("\n") if p.strip()]
    if not lines:
        return ""
    words = [len(p.split()) for p in lines]
    # Last paragraph from which PASSAGE_WORDS words remain until the end.
    remaining, last = 0, 0
    for i in range(len(lines) - 1, -1, -1):
        remaining += words[i]
        if remaining >= PASSAGE_WORDS:
            last = i
            break
    start = random.Random(f"{SEED}:{ruling['id']}").randint(0, last)
    end, n = start, 0
    while end < len(lines) and n < PASSAGE_WORDS:
        n += words[end]
        end += 1
    return "\n".join(lines[start:end])


def quotas(counts: dict[str, int], n: int) -> dict[str, int]:
    """Split n in proportion to counts, by the largest remainder: 100 -> 71/19/10.

    Returns: {label: number of rulings}.
    Called by: main(), to draw the sample in proportion to the labels of the test set.
    """
    total = sum(counts.values())
    exact = {k: n * c / total for k, c in counts.items()}
    q = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - q[k], reverse=True)[:n - sum(q.values())]:
        q[k] += 1
    return q


def read_rows(path: Path) -> list[list[str]] | None:
    """Read a CSV file as rows.

    Returns: the rows, or None if the file does not exist.
    Called by: main(), to check that the frozen sample is not changed.
    """
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def describe(values: list[int]) -> dict:
    """Returns: the median, minimum and maximum of a list of lengths.
    Called by: main(), for the length of the summaries and passages to annotate.
    """
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


# --------------------------------------------------------------------------- #

def main() -> None:
    """Draw the 100 test rulings to annotate (the first 20 for two annotators) and the 5
    pilot rulings, and write the sample CSV, its statistics and one text file per ruling
    for the annotators.

    Calls: quotas(), annotation_passage(), read_rows(), describe() and the nested rel().
    Called by: the command line (python scripts/annotation/annotation_sample.py).
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", default="jtrp")
    ap.add_argument("--dataset-dir", type=Path, default=DATASET)
    ap.add_argument("--out", type=Path, default=RESULTS_ANNOTATION / "annotation_sample.json")
    args = ap.parse_args()

    corpus_path = args.dataset_dir / f"{args.db}.json"
    labels_path = args.dataset_dir / f"{args.db}_labels.csv"
    split_path = args.dataset_dir / f"{args.db}_split.csv"
    sample_path = CITATIONS / f"{args.db}_sample.csv"
    texts_dir = args.dataset_dir / "raw" / "annotation"
    for p, script in ((corpus_path, "scrape_dgsi.py"), (labels_path, "labels.py"),
                      (split_path, "split.py")):
        if not p.exists():
            sys.exit(f"{p} not found: run scripts/{script} first")

    t0 = time.monotonic()
    stats: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    print(f"loading {corpus_path} ...", file=sys.stderr)
    with corpus_path.open(encoding="utf-8") as f:
        corpus = {r["id"]: r for r in json.load(f)}
    with labels_path.open(newline="", encoding="utf-8") as f:
        labels = {row["id"]: row["label"] for row in csv.DictReader(f)}
    with split_path.open(newline="", encoding="utf-8") as f:
        split = {row["id"]: row["split"] for row in csv.DictReader(f)}

    # ---- 1. Candidates: labelled, with a summary and a full text ----------- #
    # Sorted ids, so that the draw does not depend on the order of jtrp.json.
    candidates: dict[str, dict[str, list[str]]] = {s: {lab: [] for lab in LABELS}
                                                   for s in ("dev", "test")}
    no_text: Counter = Counter()
    for rid in sorted(labels):
        r = corpus[rid]
        if not (r.get("summary") or "").strip() or not (r.get("full_text") or "").strip():
            no_text[split[rid]] += 1
            continue
        candidates[split[rid]][labels[rid]].append(rid)

    # ---- 2. Draw the sample (test) and the pilot (dev) --------------------- #
    rng = random.Random(SEED)
    test_counts = {lab: len(candidates["test"][lab]) for lab in LABELS}
    q_sample = quotas(test_counts, SAMPLE_SIZE)
    q_double = quotas(test_counts, DOUBLE)
    double, single = [], []
    for lab in LABELS:
        drawn = rng.sample(candidates["test"][lab], q_sample[lab])
        double += drawn[:q_double[lab]]
        single += drawn[q_double[lab]:]
    pilot = [rid for lab in LABELS for rid in rng.sample(candidates["dev"][lab], PILOT[lab])]
    # Mixed order, so that an annotator who stops early has seen every label.
    rng.shuffle(double)
    rng.shuffle(single)
    rng.shuffle(pilot)
    rows = [["order", "id", "label", "set"]]
    for s, ids in (("double", double), ("single", single), ("pilot", pilot)):
        for rid in ids:
            order = f"p{len(rows) - SAMPLE_SIZE}" if s == "pilot" else str(len(rows))
            rows.append([order, rid, labels[rid], s])

    # ---- Checks ----------------------------------------------------------- #
    sample_ids = double + single
    if len(set(sample_ids)) != SAMPLE_SIZE or len(double) != DOUBLE:
        raise RuntimeError(f"drew {len(set(sample_ids))} rulings ({len(double)} double), "
                           f"expected {SAMPLE_SIZE} ({DOUBLE} double)")
    wrong_side = [rid for rid in sample_ids if split[rid] != "test"] + \
                 [rid for rid in pilot if split[rid] != "dev"]
    if wrong_side:
        raise RuntimeError(f"{len(wrong_side)} rulings on the wrong side of the split, "
                           f"e.g. {wrong_side[:3]}")
    passages = {rid: annotation_passage(corpus[rid]) for rid in sample_ids + pilot}
    if any(not p for p in passages.values()):
        raise RuntimeError("empty passage: every candidate should have a full text")
    if any(annotation_passage(corpus[rid]) != passages[rid] for rid in sample_ids[:10]):
        raise RuntimeError("annotation_passage is not deterministic")

    # ---- 3. Write (the sample is frozen once written) ---------------------- #
    old = read_rows(sample_path)
    if old is not None and old != rows:
        changed = sum(1 for a, b in zip(old[1:], rows[1:]) if a != b) + abs(len(old) - len(rows))
        sys.exit(f"sample is frozen: {sample_path} exists and about {changed} rows would change. "
                 f"Annotations refer to it; delete the file only if the group agrees.")

    # One file per ruling for the annotators, without the label (it is not
    # needed to annotate citations) and outside the repository (dgsi.pt terms).
    # Order padded to three digits, so that the files list in sample order;
    # old files go first, so that the folder holds exactly the sample.
    texts_dir.mkdir(parents=True, exist_ok=True)
    for old_text in texts_dir.glob("*.txt"):
        old_text.unlink()
    for order, rid, _, _ in rows[1:]:
        r = corpus[rid]
        name = order if order.startswith("p") else f"{int(order):03d}"
        (texts_dir / f"{name}_{rid}.txt").write_text(
            f"id: {rid}\norder: {order}\n\n"
            f"==== SUMMARY ====\n\n{r['summary'].strip()}\n\n"
            f"==== PASSAGE ====\n\n{passages[rid]}\n", encoding="utf-8")

    summary_words = [len(corpus[rid]["summary"].split()) for rid in sample_ids]
    passage_words = [len(passages[rid].split()) for rid in sample_ids]
    stats["rule"] = {
        "seed": SEED,
        "source": "test set, labelled rulings with a summary and a full text",
        "strata": "label, in proportion to the test set (largest remainder)",
        "double": f"first {DOUBLE} of the sample, annotated by two people",
        "pilot": "development set, not part of the gold standard",
        "passage": f"whole paragraphs (non-empty lines) of the raw full text, at least "
                   f"{PASSAGE_WORDS} words, first paragraph drawn with seed '{SEED}:<id>'",
    }
    stats["candidates"] = {s: {lab: len(candidates[s][lab]) for lab in LABELS}
                           for s in ("dev", "test")}
    stats["labelled_without_summary_or_full_text"] = dict(no_text)
    per_set = {s: Counter(row[2] for row in rows[1:] if row[3] == s) for s in SETS}
    stats["per_set"] = {s: {lab: per_set[s][lab] for lab in LABELS} for s in SETS}
    stats["sample_words"] = {"summary": describe(summary_words),
                             "passage": describe(passage_words),
                             "total": sum(summary_words) + sum(passage_words)}

    with sample_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # ---- Readable summary -------------------------------------------------- #
    def rel(p: Path) -> Path:
        """Returns: the path relative to the repository root, for the printed messages.
        Called by: main().
        """
        return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p

    print(f"""
Candidates   test {sum(test_counts.values())} (""" + ", ".join(
        f"{lab} {test_counts[lab]}" for lab in LABELS) + f"""), without summary or full text: {dict(no_text)}
Sample       {SAMPLE_SIZE} from test, seed {SEED}""")
    for s in SETS:
        print(f"  {s:7}  {sum(stats['per_set'][s].values()):3}  " + "  ".join(
            f"{lab} {stats['per_set'][s].get(lab, 0):3}" for lab in LABELS))
    w = stats["sample_words"]
    print(f"""Words        summary median {w['summary']['median']} (max {w['summary']['max']}), passage median {w['passage']['median']} (max {w['passage']['max']}), total {w['total']}

written to {rel(sample_path)}, {rel(args.out)} and {len(rows) - 1} texts in {rel(texts_dir)} in {time.monotonic() - t0:.0f} s""")


if __name__ == "__main__":
    main()
