#!/usr/bin/env python3
"""Measure the agreement of two annotators on the cited legal provisions.

Two annotators annotate the same rulings of the annotation sample alone (set
"double" of annotation/citations/jtrp_sample.csv, or the pilot rulings), following
annotation/citations/guidelines.md. Each writes, per ruling and part (summary or
passage), the set of distinct provisions cited, e.g. CC:483.

Cohen's kappa needs units that both annotators judge yes or no. A set of
citations has no such units: nobody writes down the articles a text does not
cite, so the "both no" cell depends on how many candidate articles one
imagines, and kappa with it. We, therefore, report two measures:

  - Cohen's kappa on the 2 x (rulings) parts: "does the part cite at least
    one scored provision?" (yes/no for both annotators);
  - positive specific agreement on the citations, 2 * both / (2 * both +
    only_a + only_b), i.e. the F1 of one annotator against the other, which
    is the value kappa tends to when the "both no" cell grows (Hripcsak and
    Rothschild, 2005); on articles (CPA:200, the main score of RQ3) and on
    the finer level with number and letter (CPA:200/2).

Both come with a 95% bootstrap interval over the rulings. It reads only local
files (no network):

  annotation/citations/jtrp_sample.csv     the sample (see scripts/annotation/annotation_sample.py)
  annotation/citations/gold_<name>.csv      one file per annotator (guidelines, Section 6)

and writes results/annotation/agreement.json (results/annotation/agreement_pilot.json for the
pilot) and annotation/citations/adjudication.csv (adjudication_pilot.csv): one row per
citation written by only one annotator, with empty columns decision (keep or
drop) and reason, for the annotators to fill in together. A file that already
has a decision is never overwritten.

Usage (from the repository root):

  python scripts/annotation/agreement.py --annotators matilda diogo        # offline, ~1 s
  python scripts/annotation/agreement.py --annotators matilda diogo --set pilot
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import CITATIONS, RESULTS_ANNOTATION, ROOT

SEED = 42
# Resamples of the rulings for the 95% intervals; more change the third
# decimal only.
BOOTSTRAP = 1000
PARTS = ("summary", "passage")
GOLD_HEADER = ["id", "part", "citation", "note"]
# Canonical form of a scored provision (guidelines, Section 2):
# <ACT>:<article>[-<suffix>][/<number>[/<letter>]], e.g. CC:829-A,
# CPP:410/2/c, L34/1987:11, DL135/1999:34, P350-A/2025:17 (the number of an
# act may carry a letter).
ACT = r"(?:(?:L|LO|DL|DLR|DR|P)\d+(?:-[A-Z])?/\d{4}|[A-Z][A-Z0-9]*)"
CITATION_RE = re.compile(rf"{ACT}:\d+(?:-[A-Za-z]+)?(?:/\d+(?:-[A-Za-z]+)?(?:/[a-z]{{1,3}})?)?")
# Not scored (guidelines, Section 4): EU law, e.g. EU:CEDH:6, and an article
# whose act cannot be told, e.g. ?:615.
EU_RE = re.compile(r"EU:\S+")
UNKNOWN_RE = re.compile(r"\?:\d+(?:-[A-Za-z]+)?(?:/\d+(?:/[a-z]{1,3})?)?")
NONE = "NONE"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def kind(citation: str) -> str:
    """'CC:483' -> 'scored', 'EU:CEDH:6' -> 'eu', '?:615' -> 'unknown', 'NONE' -> 'none'.

    Called by: read_gold(), to reject invalid citations, scored(), to keep only the
      scored ones, and main(), to count the citations of each kind.
    """
    if citation == NONE:
        return "none"
    if EU_RE.fullmatch(citation):
        return "eu"
    if UNKNOWN_RE.fullmatch(citation):
        return "unknown"
    if CITATION_RE.fullmatch(citation):
        return "scored"
    return "invalid"


def article(citation: str) -> str:
    """'CPP:410/2/c' -> 'CPP:410'; 'L34/1987:11/2' -> 'L34/1987:11'.

    Called by: scored(), to compare citations at the level of the article.
    """
    act, rest = citation.split(":", 1)
    return f"{act}:{rest.split('/')[0]}"


def read_gold(path: Path, ids: set[str]) -> dict[tuple[str, str], set[str]]:
    """Rows of one annotator for the given ids -> {(id, part): {citation, ...}}.

    Checks the format, so that agreement is never computed on rows that the
    two annotators wrote differently by mistake (guidelines, Section 6).

    Returns: {(ruling id, part): set of citations}.
    Calls: kind(), to check each citation.
    Called by: main(), for the two annotators, and extract.gold_standard(), to build the
      gold standard of the extractor.
    """
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows or [c.strip() for c in rows[0]] != GOLD_HEADER:
        raise RuntimeError(f"{path}: the first line must be {','.join(GOLD_HEADER)}")
    gold: dict[tuple[str, str], set[str]] = {}
    for n, row in enumerate(rows[1:], start=2):
        if not any(c.strip() for c in row):
            continue
        rid, part, citation = (c.strip() for c in (row + ["", "", ""])[:3])
        if rid not in ids:
            continue
        if part not in PARTS:
            raise RuntimeError(f"{path}, line {n}: part {part!r} is not summary or passage")
        if kind(citation) == "invalid":
            raise RuntimeError(f"{path}, line {n}: {citation!r} is not in the canonical form "
                               f"(guidelines, Section 2)")
        cell = gold.setdefault((rid, part), set())
        if citation in cell:
            raise RuntimeError(f"{path}, line {n}: {rid} {part} {citation} is written twice")
        cell.add(citation)
    for (rid, part), cell in gold.items():
        if NONE in cell and len(cell) > 1:
            raise RuntimeError(f"{path}: {rid} {part} has NONE and citations")
    missing = [(rid, part) for rid in sorted(ids) for part in PARTS if (rid, part) not in gold]
    if missing:
        raise RuntimeError(f"{path}: {len(missing)} parts not annotated (a part without "
                           f"provisions needs a row NONE), e.g. {missing[:3]}")
    return gold


def scored(cell: set[str], level: str) -> set[str]:
    """Scored citations of one part, on articles or on the finer level.

    Returns: the set of scored citations (cut to the article if level is 'article').
    Calls: kind() and article().
    Called by: specific_agreement() and kappa(), and extract.evaluate(), so the
      extractor is scored on the same citations.
    """
    out = {c for c in cell if kind(c) == "scored"}
    return {article(c) for c in out} if level == "article" else out


def specific_agreement(a: dict, b: dict, keys: list, level: str) -> dict:
    """Counts and positive specific agreement over the given (id, part) keys.

    Returns: the counts (both, only_a, only_b) and the agreement 2a / (2a + b + c).
    Calls: scored().
    Called by: main(), on articles and with number and letter, and for each bootstrap
      resample.
    """
    both = only_a = only_b = 0
    for k in keys:
        sa, sb = scored(a[k], level), scored(b[k], level)
        both += len(sa & sb)
        only_a += len(sa - sb)
        only_b += len(sb - sa)
    denom = 2 * both + only_a + only_b
    return {"both": both, "only_a": only_a, "only_b": only_b,
            "agreement": round(2 * both / denom, 4) if denom else None}


def kappa(a: dict, b: dict, keys: list) -> dict:
    """Cohen's kappa on 'the part cites at least one scored provision'.

    Returns: the 2x2 table, observed and chance agreement and kappa (None if undefined).
    Calls: scored().
    Called by: main().
    """
    yes_a = [bool(scored(a[k], "article")) for k in keys]
    yes_b = [bool(scored(b[k], "article")) for k in keys]
    n = len(keys)
    table = {"both_yes": sum(x and y for x, y in zip(yes_a, yes_b)),
             "only_a": sum(x and not y for x, y in zip(yes_a, yes_b)),
             "only_b": sum(y and not x for x, y in zip(yes_a, yes_b)),
             "both_no": sum(not x and not y for x, y in zip(yes_a, yes_b))}
    po = (table["both_yes"] + table["both_no"]) / n
    pa, pb = sum(yes_a) / n, sum(yes_b) / n
    # Chance agreement: both say yes, or both say no, each at their own rate.
    pe = pa * pb + (1 - pa) * (1 - pb)
    # Undefined when both annotators say the same for every part (pe = 1).
    k = (po - pe) / (1 - pe) if pe < 1 else None
    return {"table": table, "po": round(po, 4), "pe": round(pe, 4),
            "kappa": round(k, 4) if k is not None else None}


def interval(values: list[float]) -> list[float] | None:
    """2.5th and 97.5th percentile, or None.

    Called by: main(), for the 95% bootstrap intervals over rulings.
    """
    if not values:
        return None
    v = sorted(values)
    return [round(v[int(0.025 * (len(v) - 1))], 4), round(v[int(0.975 * (len(v) - 1))], 4)]


def has_decision(path: Path) -> bool:
    """Check whether the adjudication file already holds decisions.

    Returns: True if any row has a decision, so it must not be overwritten.
    Called by: main(), before writing adjudication.csv.
    """
    if not path.exists():
        return False
    with path.open(newline="", encoding="utf-8") as f:
        return any(row.get("decision", "").strip() for row in csv.DictReader(f))


# --------------------------------------------------------------------------- #

def main() -> None:
    """Compare the gold files of two annotators on the double-annotated rulings (or the
    pilot): kappa, positive specific agreement with bootstrap intervals, and the list of
    disagreements to adjudicate.

    Calls: read_gold(), kind(), kappa(), specific_agreement(), interval(),
      has_decision() and the nested rel(), fmt() and ci().
    Called by: the command line (python scripts/annotation/agreement.py --annotators A
      B, make agreement).
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--annotators", nargs=2, required=True, metavar=("A", "B"),
                    help="names in annotation/citations/gold_<name>.csv")
    ap.add_argument("--set", choices=("double", "pilot"), default="double")
    ap.add_argument("--db", default="jtrp")
    ap.add_argument("--annotation-dir", type=Path, default=CITATIONS)
    ap.add_argument("--out", type=Path, default=None,
                    help="default results/annotation/agreement.json (agreement_pilot.json for the pilot)")
    args = ap.parse_args()

    suffix = "" if args.set == "double" else "_pilot"
    out_path = args.out or RESULTS_ANNOTATION / f"agreement{suffix}.json"
    adjudication_path = args.annotation_dir / f"adjudication{suffix}.csv"
    sample_path = args.annotation_dir / f"{args.db}_sample.csv"
    if not sample_path.exists():
        sys.exit(f"{sample_path} not found: run scripts/annotation/annotation_sample.py first")
    name_a, name_b = args.annotators
    if name_a == name_b:
        sys.exit("give two different annotators")
    gold_paths = [args.annotation_dir / f"gold_{name}.csv" for name in (name_a, name_b)]
    for p in gold_paths:
        if not p.exists():
            sys.exit(f"{p} not found: one file per annotator (annotation/citations/guidelines.md, Section 6)")

    t0 = time.monotonic()
    stats: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    # ---- 1. Read both annotations of the compared rulings ------------------ #
    with sample_path.open(newline="", encoding="utf-8") as f:
        ids = [row["id"] for row in csv.DictReader(f) if row["set"] == args.set]
    if not ids:
        raise RuntimeError(f"no rulings with set = {args.set} in {sample_path}")
    a, b = (read_gold(p, set(ids)) for p in gold_paths)
    keys = [(rid, part) for rid in ids for part in PARTS]

    # ---- 2. Agreement ------------------------------------------------------ #
    stats["annotators"] = {"a": name_a, "b": name_b}
    stats["set"] = args.set
    stats["rulings"] = len(ids)
    stats["parts"] = len(keys)
    stats["rule"] = {
        "kappa": "Cohen's kappa per part (summary, passage): cites at least one scored provision",
        "specific_agreement": "2 * both / (2 * both + only_a + only_b) over the sets of distinct "
                              "scored provisions per part, summed over all parts",
        "levels": "article (CPA:200) and fine (CPA:200/2, with number and letter)",
        "not_scored": "EU:..., ?:..., NONE (counted per annotator)",
        "interval": f"95% bootstrap over rulings (both parts together), {BOOTSTRAP} resamples, "
                    f"seed {SEED}",
    }
    stats["kappa"] = kappa(a, b, keys)
    stats["specific_agreement"] = {
        level: {"all": specific_agreement(a, b, keys, level),
                **{part: specific_agreement(a, b, [k for k in keys if k[1] == part], level)
                   for part in PARTS}}
        for level in ("article", "fine")}

    # ---- 3. Bootstrap intervals -------------------------------------------- #
    # Resample rulings, not parts or citations: the citations of one ruling
    # are not independent of each other.
    rng = random.Random(SEED)
    boot: dict[str, list[float]] = {"kappa": [], "article": [], "fine": []}
    for _ in range(BOOTSTRAP):
        drawn = [rng.choice(ids) for _ in ids]
        # Same ruling drawn twice = two units; tag the keys to keep both.
        ra, rb, rkeys = {}, {}, []
        for i, rid in enumerate(drawn):
            for part in PARTS:
                k = (f"{i}:{rid}", part)
                ra[k], rb[k] = a[(rid, part)], b[(rid, part)]
                rkeys.append(k)
        k = kappa(ra, rb, rkeys)["kappa"]
        if k is not None:
            boot["kappa"].append(k)
        for level in ("article", "fine"):
            v = specific_agreement(ra, rb, rkeys, level)["agreement"]
            if v is not None:
                boot[level].append(v)
    stats["kappa"]["ci95"] = interval(boot["kappa"])
    stats["kappa"]["undefined_resamples"] = BOOTSTRAP - len(boot["kappa"])
    for level in ("article", "fine"):
        stats["specific_agreement"][level]["all"]["ci95"] = interval(boot[level])

    # ---- 4. Unscored rows and disagreements -------------------------------- #
    stats["not_scored"] = {
        name: {t: sum(kind(c) == t for k in keys for c in g[k]) for t in ("eu", "unknown", "none")}
        for name, g in ((name_a, a), (name_b, b))}
    # Every row written by only one annotator, scored or not, on the finer
    # level: the adjudicated gold standard keeps number and letter.
    disagreements = []
    for rid, part in keys:
        ca, cb = a[(rid, part)] - {NONE}, b[(rid, part)] - {NONE}
        for c in sorted(ca ^ cb):
            disagreements.append({"id": rid, "part": part, "citation": c,
                                  "annotator": name_a if c in ca else name_b})
    stats["disagreements"] = disagreements

    # ---- Checks ------------------------------------------------------------ #
    t = stats["kappa"]["table"]
    if sum(t.values()) != len(keys):
        raise RuntimeError(f"kappa table counts {sum(t.values())} parts, expected {len(keys)}")
    fine = stats["specific_agreement"]["fine"]["all"]
    n_scored = sum(1 for d in disagreements if kind(d["citation"]) == "scored")
    if fine["only_a"] + fine["only_b"] != n_scored:
        raise RuntimeError(f"{n_scored} scored disagreements listed, but the counts give "
                           f"{fine['only_a'] + fine['only_b']}")

    # ---- 5. Write ---------------------------------------------------------- #
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    # Disagreements are resolved by discussion and recorded, not silently
    # fixed (guidelines, Section 7), so a file with decisions is kept.
    if has_decision(adjudication_path):
        adjudication_note = f"kept {adjudication_path.name}: it already has decisions"
    else:
        args.annotation_dir.mkdir(parents=True, exist_ok=True)
        with adjudication_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "part", "citation", "annotator", "decision", "reason"])
            for d in disagreements:
                w.writerow([d["id"], d["part"], d["citation"], d["annotator"], "", ""])
        adjudication_note = f"wrote {len(disagreements)} rows to {adjudication_path.name}"

    # ---- Readable summary -------------------------------------------------- #
    def rel(p: Path) -> Path:
        """Returns: the path relative to the repository root, for the printed messages.
        Called by: main().
        """
        return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p

    def fmt(v) -> str:
        """Returns: a number with 3 decimals, or 'n/a'.
        Called by: main(), for the printed summary.
        """
        return "n/a" if v is None else f"{v:.3f}"

    def ci(v) -> str:
        """Returns: an interval as '[low, high]', or 'n/a'.
        Called by: main(), for the printed summary.
        """
        return "n/a" if v is None else f"[{v[0]:.3f}, {v[1]:.3f}]"

    k = stats["kappa"]
    print(f"""
Annotators   {name_a} (a), {name_b} (b), set {args.set}: {len(ids)} rulings, {len(keys)} parts
Kappa        cites a provision: both yes {t['both_yes']}, only a {t['only_a']}, only b {t['only_b']}, both no {t['both_no']}
             po {fmt(k['po'])}  pe {fmt(k['pe'])}  kappa {fmt(k['kappa'])}  95% {ci(k['ci95'])}""")
    for level in ("article", "fine"):
        s = stats["specific_agreement"][level]
        print(f"Agreement    {level:7}  both {s['all']['both']:3}  only a {s['all']['only_a']:3}  "
              f"only b {s['all']['only_b']:3}  -> {fmt(s['all']['agreement'])}  "
              f"95% {ci(s['all']['ci95'])}  (summary {fmt(s['summary']['agreement'])}, "
              f"passage {fmt(s['passage']['agreement'])})")
    for name, c in stats["not_scored"].items():
        print(f"Not scored   {name:10} EU {c['eu']:3}  ?: {c['unknown']:3}  NONE {c['none']:3}")
    print(f"""Disagree     {len(disagreements)} rows ({n_scored} scored)

written to {rel(out_path)}; {adjudication_note} in {time.monotonic() - t0:.1f} s""")


if __name__ == "__main__":
    main()
