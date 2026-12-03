"""Independent naming of the civil topics: the human half of the RQ2 criterion.

RQ2 is answered positively if the mean c_v is at least 0.50 and at least 70%
of the topics are given the same name by two group members working
independently (Table "success criteria" in the paper). This script handles
the second part, in three steps:

  1. sheets   one blank sheet per namer, annotation/topics/naming_<namer>.csv:
              for each topic its 8 top terms and 3 representative rulings
              (dgsi.pt links), without the names or interpretations of
              topics.json. The namers fill in the column "name".
                  python scripts/topics/naming.py sheets --namers flavia PERSON2
  2. compare  puts the two names side by side, in annotation/topics/comparison.csv,
              for a third person to fill in the column "same" (1 or 0).
                  python scripts/topics/naming.py compare --namers flavia PERSON2
  3. score    counts the matches and writes results/topics/naming.json.
                  python scripts/topics/naming.py score

PERSON2 is a placeholder: use the second namer's ID once it is known.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import RESULTS_TOPICS, TOPIC_NAMING

TARGET = 0.70   # share of topics with the same name, fixed before the experiments
SHEET = ["topic", "terms", "ruling_1", "ruling_2", "ruling_3", "name", "note"]
COMPARISON = TOPIC_NAMING / "comparison.csv"


def topics():
    """Returns: the 12 topics of results/topics/topics.json (terms and representative
      rulings).
    Called by: sheets().
    """
    return json.loads((RESULTS_TOPICS / "topics.json").read_text(encoding="utf-8"))["topics"]


def sheet_path(namer):
    """Returns: the path of a namer's sheet, annotation/topics/naming_<namer>.csv.
    Called by: sheets() and read_names().
    """
    return TOPIC_NAMING / f"naming_{namer}.csv"


def sheets(namers):
    """Write one blank naming sheet per namer, with the terms and three rulings of each
    topic but not our names; a sheet that exists is never overwritten.

    Calls: topics() and sheet_path().
    Called by: the command line (`naming.py sheets`).
    """
    TOPIC_NAMING.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, t in enumerate(topics(), 1):
        links = [f"{e['case_number']} {e['url']}" for e in t["examples"][:3]]
        rows.append({"topic": f"T{i:02d}", "terms": ", ".join(t["terms"]),
                     **{f"ruling_{j}": link for j, link in enumerate(links, 1)},
                     "name": "", "note": ""})
    for namer in namers:
        path = sheet_path(namer)
        if path.exists():  # never overwrite names already written
            print(f"skipped {path}: it exists")
            continue
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, SHEET, quoting=csv.QUOTE_ALL)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {path} ({len(rows)} topics)")


def read_names(namer):
    """Read a namer's sheet and check that every topic has a name.

    Returns: {topic: row}.
    Calls: sheet_path().
    Called by: compare().
    """
    with sheet_path(namer).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    missing = [r["topic"] for r in rows if not r["name"].strip()]
    if missing:
        sys.exit(f"{sheet_path(namer)}: no name for {', '.join(missing)}")
    return {r["topic"]: r for r in rows}


def compare(namers):
    """Put the two namers' names side by side in annotation/topics/comparison.csv, with an
    empty 'same' column for the comparison.

    Calls: read_names(), for both namers.
    Called by: the command line (`naming.py compare`).
    """
    a, b = namers
    first, second = read_names(a), read_names(b)
    if COMPARISON.exists():
        sys.exit(f"{COMPARISON} exists: delete it to compare again")
    with COMPARISON.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(["topic", "terms", f"name_{a}", f"name_{b}", "same", "note"])
        for topic, row in first.items():
            writer.writerow([topic, row["terms"], row["name"], second[topic]["name"], "", ""])
    print(f"wrote {COMPARISON}: a third person fills in 'same' (1 or 0)")


def score():
    """Count the topics marked as the same name in comparison.csv and write
    results/topics/naming.json (share and whether it reaches the 70% target).

    Called by: the command line (`naming.py score`, make naming).
    """
    with COMPARISON.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if any(r["same"].strip() not in ("0", "1") for r in rows):
        sys.exit(f"{COMPARISON}: every row needs 'same' = 1 or 0")
    same = sum(r["same"].strip() == "1" for r in rows)
    out = {"topics": len(rows), "same_name": same, "share": same / len(rows),
           "target": TARGET, "passes": same / len(rows) >= TARGET,
           "namers": [c[len("name_"):] for c in rows[0] if c.startswith("name_")],
           "different": [r["topic"] for r in rows if r["same"].strip() == "0"]}
    path = RESULTS_TOPICS / "naming.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{same} of {len(rows)} topics named the same ({out['share']:.0%}, target {TARGET:.0%}): "
          f"{'passes' if out['passes'] else 'fails'}\nwrote {path}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["sheets", "compare", "score"])
    cli.add_argument("--namers", nargs="+", default=["flavia", "PERSON2"], help="namer IDs (two for compare)")
    args = cli.parse_args()
    if args.command == "compare" and len(args.namers) != 2:
        cli.error("compare needs exactly two namers")
    {"sheets": lambda: sheets(args.namers), "compare": lambda: compare(args.namers), "score": score}[args.command]()
