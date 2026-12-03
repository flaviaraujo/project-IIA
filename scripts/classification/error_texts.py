"""Misclassified rulings with their metadata and text, for the error analysis.

Reads results/classification/errors.csv (written by `classify.py test`: the
test errors plus out-of-fold errors of the development set) and the corpus,
and writes dataset/raw/errors_for_analysis.csv (not in git: it holds the
texts). The court section (`notes`), the type of procedure and the
descriptors are shown only to understand each error; the classifier never
used them.

  python scripts/classification/error_texts.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/
from paths import RAW, RESULTS_CLASSIFICATION
from text.rulings import rulings


def one_line(text) -> str:
    """Returns: the text on one line, with runs of whitespace replaced by one space.
    Called by: the module code below, to put the summary and texts of each misclassified
      ruling in one CSV cell.
    """
    return " ".join((text or "").split())


errors = list(csv.DictReader((RESULTS_CLASSIFICATION / "errors.csv").open(encoding="utf-8-sig")))
wanted = {e["id"] for e in errors}
found = {r["id"]: r for r in rulings() if r["id"] in wanted}   # reads jtrp.json one ruling at a time

out = RAW / "errors_for_analysis.csv"
cols = ["source", "id", "url", "true", "predicted", "notes", "procedural_type", "descriptors",
        "words", "summary", "start", "end"]
with out.open("w", encoding="utf-8-sig", newline="") as f:     # utf-8-sig: opens in Excel
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for e in errors:
        r = found.get(e["id"], {})
        text = one_line(r.get("full_text"))
        w.writerow({"source": e["source"], "id": e["id"], "url": e["url"],
                    "true": e["true"], "predicted": e["predicted"],
                    "notes": one_line(r.get("notes")),
                    "procedural_type": one_line(r.get("procedural_type")),
                    "descriptors": "; ".join(r.get("descriptors") or []),
                    "words": len(text.split()),
                    "summary": one_line(r.get("summary")),
                    "start": text[:3000], "end": text[-1500:]})
print(f"{len(found)} of {len(errors)} rulings written to {out.relative_to(RAW.parent.parent)}")