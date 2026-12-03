#!/usr/bin/env python3
"""Derive the area-of-law label of every ruling from its court section.

The court section (field `notes`) is written in about a hundred ways, e.g.
"4ª SECÇÃO (SOCIAL)", "4. ª SECÇÃO SOCIAL", "4.ª SEÇÃO SOCIAL". We normalise
it to a section number and an optional addition ("4", "social"), and map that
to an area of law (civil, criminal, labour). Rulings whose area cannot be
told without guessing are excluded and listed with the reason. It reads only
local files (no network):

  dataset/jtrp.json          the parsed corpus (see scripts/data/scrape_dgsi.py)

and writes dataset/jtrp_labels.csv (id, label, label source; no text) and
results/corpus/labels.json, plus a readable summary on screen.

Usage (from the repository root):

  python scripts/data/labels.py                 # offline, ~15 s, ~5.5 GB of RAM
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

# Section number at the start of the field, after any stray punctuation:
# '5ª', '3. ª', '2 . ª', '.5ª', '1^', '4º', '3,ª'.
SECTION_NUM_RE = re.compile(r"^\W*([1-5])(?![0-9])")
# The word "secção" in every spelling found: SECÇÃO, SEÇÃO, SECÇAO, SECCÃO, SECCÇÃO.
SECTION_WORD_RE = re.compile(r"SEC|SEÇ")
# Additions, tolerant of the typos found (CRIMNAL, CIMINAL, CRMINAL, CRIMIMNAL,
# CRIMININAL; SOCAL), but not of other words ending in -AL such as COMERCIAL.
CRIMINAL_RE = re.compile(r"\bC[RI]\w*M\w*AL\b")
SOCIAL_RE = re.compile(r"\bSOC")
# Regulatory offences (contra-ordenações), e.g. "RECURSO PENAL; CONTRA-ORDENAÇÃO
# LABORAL": the labour section hears them too, so they say nothing about the area.
OFFENCE_RE = re.compile(r"CONTRA[- ]?ORDENA")

# Areas of the court sections, from the list of judges per section on
# www.trp.pt/magistrados-judiciais (accessed November 2026), which uses the
# same "Secção Judicial" numbering as this field. The mapping holds in every
# year 2022-2026: see section_by_year in the output, where each section keeps
# the same kind of procedure.
SECTION_AREA = {"1": "criminal", "2": "civil", "3": "civil", "5": "civil"}
# The 4th section is both the social (labour) section and the second criminal
# section, so only the addition tells them apart.
ADDITION_AREA = {"social": "labour", "criminal": "criminal"}
LABELS = ("civil", "criminal", "labour")

# Above this share of excluded rulings the field has probably changed format
# (the snapshot of November 2026 has far fewer), so we stop instead of
# silently dropping data.
MAX_EXCLUDED_SHARE = 0.01


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def normalise_section(raw: str) -> tuple[str | None, str]:
    """'4. ª SECÇÃO (SOCIAL)' -> ('4', 'social'); '5ª SECÇÃO' -> ('5', ''); '2ª PARTE' -> (None, '').

    Returns: (section number or None, addition: 'social', 'criminal' or '').
    Called by: label_ruling(), to read the section of each ruling, and main(), to count
      the different ways the sections are written.
    """
    s = raw.upper()
    m = SECTION_NUM_RE.match(s)
    addition = "social" if SOCIAL_RE.search(s) else "criminal" if CRIMINAL_RE.search(s) else ""
    # A number alone is not enough ('2ª PARTE'): it must be followed by the
    # word "secção" or an addition ('4. ª (CRIMINAL)').
    if not m or not (SECTION_WORD_RE.search(s) or addition):
        return None, ""
    return m.group(1), addition


def procedure_family(procedural_type: str) -> str:
    """'RECURSO PENAL (CONFERÊNCIA)' -> 'criminal'; 'APELAÇÃO' -> 'appeal'; 'RECLAMAÇÃO' -> 'other'.

    Returns: 'offence', 'criminal', 'appeal' or 'other'.
    Called by: label_ruling(), to decide the 4th section without an addition, and
      main(), to report the procedural types of the excluded rulings.
    """
    pt = procedural_type.upper()
    if OFFENCE_RE.search(pt):
        return "offence"
    if "PENAL" in pt or pt.startswith("CONFER"):
        return "criminal"
    if "APELA" in pt:
        return "appeal"
    return "other"


def label_ruling(ruling: dict) -> tuple[str | None, str]:
    """Area of law and how it was found, or None and why it was excluded.

    The procedural type is used only for the 4th section without an addition,
    where 315 of 335 rulings in the snapshot are criminal appeals. The rest
    (APELAÇÃO, RECLAMAÇÃO, conflicts of jurisdiction, empty) mix civil, labour
    and criminal cases, so they are excluded. The procedural type must,
    therefore, never be an input of the classifier, or the label would leak.

    Returns: (label or None, how it was found or why it was excluded).
    Calls: normalise_section() and procedure_family().
    Called by: main(), for every ruling of the corpus, and demo.known_label(), to label
      a new ruling the same way.
    """
    num, addition = normalise_section(ruling.get("notes", ""))
    if num is None:
        return None, "no_section"
    if num == "4":
        if addition:
            return ADDITION_AREA[addition], "section"
        if procedure_family(ruling.get("procedural_type", "")) == "criminal":
            return "criminal", "section+procedural_type"
        return None, "section_4_unclear"
    area = SECTION_AREA[num]
    # e.g. '5. ª SECÇÃO SOCIAL': the number says civil, the addition labour.
    if addition and ADDITION_AREA[addition] != area:
        return None, "section_conflict"
    return area, "section"


# --------------------------------------------------------------------------- #

def main() -> None:
    """Label every ruling (civil, criminal or labour) and write dataset/jtrp_labels.csv and
    results/corpus/labels.json.

    Calls: label_ruling() for each ruling; normalise_section() and procedure_family()
      for the statistics of the report.
    Called by: the command line (python scripts/data/labels.py, make labels).
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", default="jtrp")
    ap.add_argument("--dataset-dir", type=Path, default=DATASET)
    ap.add_argument("--out", type=Path, default=RESULTS_CORPUS / "labels.json")
    args = ap.parse_args()

    corpus_path = args.dataset_dir / f"{args.db}.json"
    labels_path = args.dataset_dir / f"{args.db}_labels.csv"
    if not corpus_path.exists():
        sys.exit(f"{corpus_path} not found: run scripts/data/scrape_dgsi.py first")

    t0 = time.monotonic()
    stats: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    print(f"loading {corpus_path} ...", file=sys.stderr)
    with corpus_path.open(encoding="utf-8") as f:
        corpus = json.load(f)

    # ---- 1. Label every ruling -------------------------------------------- #
    labelled: list[tuple[str, str, str]] = []           # (id, label, source)
    excluded: list[dict] = []
    per_year: dict[str, Counter] = defaultdict(Counter)
    # Section x year x kind of procedure: shows whether a section number kept
    # its meaning over the years (e.g. section 2 hears only civil appeals).
    section_by_year: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for r in corpus:
        year = r["decision_date"][:4]
        num, addition = normalise_section(r.get("notes", ""))
        key = f"{num}-{addition}" if addition else (num or "none")
        section_by_year[key][year][procedure_family(r.get("procedural_type", ""))] += 1

        label, how = label_ruling(r)
        if label is None:
            excluded.append({"id": r["id"], "decision_date": r["decision_date"],
                             "notes": r.get("notes", ""),
                             "procedural_type": r.get("procedural_type", ""),
                             "reason": how})
        else:
            labelled.append((r["id"], label, how))
            per_year[year][label] += 1

    # ---- Checks ----------------------------------------------------------- #
    ids = [i for i, _, _ in labelled] + [e["id"] for e in excluded]
    if len(ids) != len(corpus) or len(set(ids)) != len(ids):
        raise RuntimeError(f"{len(ids)} labels or exclusions for {len(corpus)} rulings, "
                           f"{len(ids) - len(set(ids))} repeated ids: every ruling must appear once")
    if len(excluded) > MAX_EXCLUDED_SHARE * len(corpus):
        raise RuntimeError(f"{len(excluded)} rulings excluded (> {MAX_EXCLUDED_SHARE:.0%}): "
                           f"has the court section field changed format? see {args.out}")
    missing = [(y, lab) for y in sorted(per_year) for lab in LABELS if not per_year[y][lab]]
    if missing:
        raise RuntimeError(f"classes missing in some years {missing}: a temporal split would "
                           f"have no examples of them")

    # ---- 2. Write ---------------------------------------------------------- #
    counts = Counter(lab for _, lab, _ in labelled)
    stats["rules"] = {
        "source": "www.trp.pt/magistrados-judiciais (accessed November 2026)",
        "section_area": SECTION_AREA,
        "section_4_addition_area": ADDITION_AREA,
        "section_4_without_addition": "criminal if the procedural type is a criminal "
                                      "appeal (RECURSO PENAL, CONFERÊNCIA), else excluded",
    }
    stats["rulings"] = len(corpus)
    stats["labelled"] = len(labelled)
    stats["labels"] = {lab: counts[lab] for lab in LABELS}
    stats["label_share"] = {lab: round(counts[lab] / len(labelled), 4) for lab in LABELS}
    stats["label_source"] = dict(Counter(how for _, _, how in labelled).most_common())
    stats["labels_per_year"] = {y: {lab: per_year[y][lab] for lab in LABELS}
                                for y in sorted(per_year)}
    stats["excluded"] = {
        "rulings": len(excluded),
        "by_reason": dict(Counter(e["reason"] for e in excluded).most_common()),
        "list": excluded,
    }
    stats["section_by_year"] = {
        key: {y: dict(c.most_common()) for y, c in sorted(years.items())}
        for key, years in sorted(section_by_year.items())
    }

    with labels_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "label_source"])
        w.writerows(labelled)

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
Rulings      {len(corpus)}, of which {len(labelled)} labelled and {len(excluded)} excluded
Labels       {', '.join(f'{lab}: {counts[lab]} ({100 * stats['label_share'][lab]:.1f}%)' for lab in LABELS)}
Source       {', '.join(f'{k}: {n}' for k, n in stats['label_source'].items())}
Excluded     {', '.join(f'{k}: {n}' for k, n in stats['excluded']['by_reason'].items())}
Per year""")
    for y, c in stats["labels_per_year"].items():
        print(f"  {y}       " + "  ".join(f"{lab} {c[lab]:5}" for lab in LABELS))
    print(f"\nwritten to {rel(labels_path)} and {rel(args.out)} "
          f"in {time.monotonic() - t0:.0f} s")


if __name__ == "__main__":
    main()
