#!/usr/bin/env python3
"""Split the rulings into a development and a test set by decision date.

The test set holds the newest rulings (decided in 2026), as a law firm would
train on past rulings and then classify new ones. Rulings of the same
proceedings share facts and often whole passages, so each proceedings stays
on one side: it goes to the test set only if its first ruling is on or after
the cut date. There is no randomness, hence no seed. It reads only local
files (no network):

  dataset/jtrp.json          the parsed corpus (see scripts/data/scrape_dgsi.py)
  dataset/jtrp_labels.csv    area-of-law labels (see scripts/data/labels.py)

and writes dataset/jtrp_split.csv (id, split, group; no text) and
results/corpus/split.json, plus a readable summary on screen. Once the split file
exists it is frozen: the script stops instead of writing a different split.

Usage (from the repository root):

  python scripts/data/split.py                  # offline, ~10 s, ~5.5 GB of RAM
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import DATASET, RESULTS_CORPUS, ROOT

# First day of the test set. Chosen from counts only, before any model: the
# rulings of 2026 are 17% of the labelled ones (16% once earlier proceedings
# stay in dev), with the same class shares as the earlier years and enough
# labour rulings (153 in the test set) for a per-class F1 score.
CUT_DATE = "2026-01-01"
# Proceedings number (NUIPC) without the suffix of the sub-proceedings or the
# appeal: '2688/17.4T8VNG-W.P1' -> '2688/17.4T8VNG' (number/year.check digit +
# 5-character service code). Tolerant of the stray spaces and commas found.
CASE_RE = re.compile(r"^\s*(\d+)\s*/+\s*(\d{2})\s*[.,]\s*(\d)\s*/?([A-Z][A-Z0-9][A-Z]{3})")
LABELS = ("civil", "criminal", "labour")
SPLITS = ("dev", "test")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def proceedings(case_number: str) -> tuple[str, bool]:
    """'2688/17.4T8VNG-W.P1' -> ('2688/17.4T8VNG', True); unreadable -> (the number itself, False).

    Returns: (proceedings number, whether the case number could be read).
    Called by: main(), to keep the rulings of the same proceedings on one side, and
      demo.analyse(), to exclude the query's own proceedings from the similar rulings.
    """
    m = CASE_RE.match(case_number.upper())
    if not m:
        # Its own group: we cannot tell which proceedings it belongs to.
        return case_number.strip().upper(), False
    return f"{m.group(1)}/{m.group(2)}.{m.group(3)}{m.group(4)}", True


def read_rows(path: Path) -> list[list[str]] | None:
    """Read a CSV file as rows.

    Returns: the rows, or None if the file does not exist.
    Called by: main(), to compare a new split with the frozen one and refuse to change
      it.
    """
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


# --------------------------------------------------------------------------- #

def main() -> None:
    """Put every ruling in the development or the test set (the rulings of 2026, in new
    proceedings only) and write dataset/jtrp_split.csv and results/corpus/split.json.

    Calls: proceedings() to group the rulings and read_rows() to check the frozen split.
    Called by: the command line (python scripts/data/split.py, make split).
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", default="jtrp")
    ap.add_argument("--dataset-dir", type=Path, default=DATASET)
    ap.add_argument("--out", type=Path, default=RESULTS_CORPUS / "split.json")
    args = ap.parse_args()

    corpus_path = args.dataset_dir / f"{args.db}.json"
    labels_path = args.dataset_dir / f"{args.db}_labels.csv"
    split_path = args.dataset_dir / f"{args.db}_split.csv"
    if not corpus_path.exists():
        sys.exit(f"{corpus_path} not found: run scripts/data/scrape_dgsi.py first")
    if not labels_path.exists():
        sys.exit(f"{labels_path} not found: run scripts/data/labels.py first")

    t0 = time.monotonic()
    stats: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    print(f"loading {corpus_path} ...", file=sys.stderr)
    with corpus_path.open(encoding="utf-8") as f:
        # Keep only what the split needs, not the texts.
        corpus = [(r["id"], r["decision_date"], r.get("case_number", ""))
                  for r in json.load(f)]
    with labels_path.open(newline="", encoding="utf-8") as f:
        labels = {row["id"]: row["label"] for row in csv.DictReader(f)}

    # ---- 1. Group the rulings by proceedings -------------------------------- #
    group_of: dict[str, str] = {}
    members: dict[str, list[tuple[str, str]]] = defaultdict(list)   # group -> (id, date)
    unreadable: list[dict] = []
    for rid, date, case in corpus:
        group, ok = proceedings(case)
        if not ok:
            unreadable.append({"id": rid, "case_number": case})
        group_of[rid] = group
        members[group].append((rid, date))

    # ---- 2. Side of each proceedings: the date of its first ruling ---------- #
    first_date = {g: min(d for _, d in m) for g, m in members.items()}
    split_of = {rid: "test" if first_date[group_of[rid]] >= CUT_DATE else "dev"
                for rid, _, _ in corpus}
    # Rulings of 2026 in proceedings that started earlier: kept in dev, so the
    # test set holds only new proceedings (dropping them would lose data).
    moved = [{"id": rid, "decision_date": date, "group": group_of[rid]}
             for rid, date, _ in corpus if date >= CUT_DATE and split_of[rid] == "dev"]
    multi_label = sorted(g for g, m in members.items()
                         if len({labels[i] for i, _ in m if i in labels}) > 1)

    # ---- Checks ----------------------------------------------------------- #
    ids = [rid for rid, _, _ in corpus]
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"{len(ids) - len(set(ids))} repeated ids in {corpus_path}")
    if set(labels) - set(ids):
        raise RuntimeError(f"{len(set(labels) - set(ids))} labelled ids not in the corpus: "
                           f"run scripts/data/labels.py again")
    both = [g for g, m in members.items() if len({split_of[i] for i, _ in m}) > 1]
    if both:
        raise RuntimeError(f"{len(both)} proceedings on both sides, e.g. {both[:3]}")
    early = [rid for rid, date, _ in corpus if split_of[rid] == "test" and date < CUT_DATE]
    if early:
        raise RuntimeError(f"{len(early)} test rulings before {CUT_DATE}, e.g. {early[:3]}")
    per_split: dict[str, Counter] = {s: Counter() for s in SPLITS}
    for rid, lab in labels.items():
        per_split[split_of[rid]][lab] += 1
    missing = [(s, lab) for s in SPLITS for lab in LABELS if not per_split[s][lab]]
    if missing:
        raise RuntimeError(f"classes missing on some side {missing}")

    # ---- 3. Write (the split is frozen once written) ------------------------ #
    rows = [["id", "split", "group"]] + [[rid, split_of[rid], group_of[rid]]
                                         for rid, _, _ in sorted(corpus, key=lambda r: (r[1], r[0]))]
    old = read_rows(split_path)
    if old is not None and old != rows:
        changed = sum(1 for a, b in zip(old[1:], rows[1:]) if a != b) + abs(len(old) - len(rows))
        sys.exit(f"split is frozen: {split_path} exists and about {changed} rows would change. "
                 f"The test set must not be redrawn; delete the file only if the group agrees.")

    sizes = Counter(split_of.values())
    per_year: dict[str, dict[str, Counter]] = {s: defaultdict(Counter) for s in SPLITS}
    for rid, date, _ in corpus:
        per_year[split_of[rid]][date[:4]][labels.get(rid, "unlabelled")] += 1

    stats["rule"] = {
        "cut_date": CUT_DATE,
        "group": "proceedings number without the suffix of the sub-proceedings or "
                 "the appeal, e.g. 2688/17.4T8VNG-W.P1 -> 2688/17.4T8VNG",
        "side": "test if the first ruling of the proceedings is on or after the cut date, "
                "else dev",
    }
    stats["rulings"] = len(corpus)
    stats["rulings_per_split"] = {s: sizes[s] for s in SPLITS}
    stats["date_range"] = {s: [min(d for i, d, _ in corpus if split_of[i] == s),
                               max(d for i, d, _ in corpus if split_of[i] == s)]
                           for s in SPLITS}
    stats["labelled_per_split"] = {s: sum(per_split[s].values()) for s in SPLITS}
    stats["labels_per_split"] = {s: {lab: per_split[s][lab] for lab in LABELS} for s in SPLITS}
    stats["label_share_per_split"] = {
        s: {lab: round(per_split[s][lab] / sum(per_split[s].values()), 4) for lab in LABELS}
        for s in SPLITS}
    stats["per_split_year"] = {s: {y: dict(c) for y, c in sorted(per_year[s].items())}
                               for s in SPLITS}
    stats["groups"] = {
        "proceedings": len(members),
        "with_more_than_one_ruling": sum(len(m) > 1 for m in members.values()),
        "rulings_in_these": sum(len(m) for m in members.values() if len(m) > 1),
        "with_more_than_one_label": multi_label,
    }
    stats["moved_to_dev"] = {"rulings": len(moved),
                             "proceedings": len({m["group"] for m in moved}),
                             "list": moved}
    stats["unreadable_case_numbers"] = {"rulings": len(unreadable), "list": unreadable}

    with split_path.open("w", newline="", encoding="utf-8") as f:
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
Rulings      {len(corpus)}: dev {sizes['dev']}, test {sizes['test']} (cut {CUT_DATE})
Dates        dev {' to '.join(stats['date_range']['dev'])}, test {' to '.join(stats['date_range']['test'])}
Proceedings  {len(members)}, of which {stats['groups']['with_more_than_one_ruling']} with more than one ruling ({stats['groups']['rulings_in_these']} rulings)
Moved        {len(moved)} rulings of {CUT_DATE[:4]} in {stats['moved_to_dev']['proceedings']} earlier proceedings kept in dev
Unreadable   {len(unreadable)} case numbers (each its own group)
Labelled per split""")
    for s in SPLITS:
        n = stats["labelled_per_split"][s]
        print(f"  {s:5}      {n:5}  " + "  ".join(
            f"{lab} {per_split[s][lab]:5} ({100 * stats['label_share_per_split'][s][lab]:.1f}%)"
            for lab in LABELS))
    print(f"\nwritten to {rel(split_path)} and {rel(args.out)} "
          f"in {time.monotonic() - t0:.0f} s")


if __name__ == "__main__":
    main()
