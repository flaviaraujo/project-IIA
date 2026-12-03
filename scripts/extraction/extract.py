"""Extract entities from a ruling or evaluate provisions on the frozen gold sample."""
import argparse
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from tempfile import NamedTemporaryFile

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import CITATIONS, EXTRACTION_DIR, RESULTS_EXTRACTION
from annotation.agreement import PARTS, read_gold, scored
from annotation.annotation_sample import annotation_passage
from extraction.entities import entities
from text.rulings import rows, rulings


def gold_standard():
    """Build the gold standard of the 100 annotated rulings: one annotator's file, plus the
    second annotator's citations on the double rulings that the adjudication decided to
    keep.

    Returns: (set of the 100 ruling ids, {(id, part): set of citations}).
    Calls: rows() (rulings.py) and read_gold() (agreement.py), which checks the format.
    Called by: evaluate().
    """
    sample = rows(CITATIONS / "jtrp_sample.csv")
    ids = {r["id"] for r in sample if r["set"] in {"double", "single"}}
    double = {r["id"] for r in sample if r["set"] == "double"}
    if len(ids) != 100:
        raise ValueError("Expected the frozen 100-document evaluation set")
    folder = CITATIONS
    gold = read_gold(folder / "gold_flavia.csv", ids)
    other = read_gold(folder / "gold_matilda.csv", double)
    decisions = {(r["id"], r["part"], r["citation"]): r["decision"]
                 for r in rows(folder / "adjudication.csv")}
    for key, second in other.items():
        first = gold[key]
        merged = first & second
        for citation in first ^ second:
            decision = decisions.get((*key, citation))
            if decision not in {"keep", "drop"}:
                raise ValueError(f"Unresolved disagreement: {key} {citation}")
            if decision == "keep":
                merged.add(citation)
        gold[key] = merged
    return ids, gold


def evaluate():
    """Run the extractor on the summary and the annotated passage of each of the 100
    rulings and compare it with the gold standard, at article level and with number and
    letter; write micro precision and recall with bootstrap intervals to
    results/extraction/extraction.json.

    Calls: gold_standard(), rulings(), entities(), annotation_passage()
      (annotation_sample.py, so the same passage is read) and scored() (agreement.py, so
      the same citations are scored).
    Called by: main(), for --evaluate (make extraction).
    """
    ids, gold = gold_standard()
    counts = {"article": [], "fine": []}
    predictions = {}
    metadata = 0
    for r in rulings():
        rid = r["id"]
        if rid not in ids:
            continue
        metadata += bool(r.get("national_legislation"))
        parts = {"summary": entities(r["summary"]), "passage": entities(annotation_passage(r))}
        predictions[rid] = parts
        for level in counts:
            doc = Counter()
            for part in PARTS:
                predicted = scored(parts[part]["citations"], level)
                reference = scored(gold[rid, part], level)
                doc.update(tp=len(predicted & reference), fp=len(predicted-reference),
                           fn=len(reference-predicted))
            counts[level].append([doc["tp"], doc["fp"], doc["fn"]])
    if predictions.keys() != ids:
        raise ValueError("Corpus is missing annotated documents")
    result = dict(documents=len(ids), parts=2*len(ids), documents_with_legislation_metadata=metadata)
    for level, values in counts.items():
        arr = np.array(values)
        tp, fp, fn = arr.sum(axis=0).tolist()
        rng = np.random.default_rng(42)
        t, f, n = arr[rng.integers(len(ids), size=(2000, len(ids)))].sum(axis=1).T
        result[level] = dict(tp=tp, fp=fp, fn=fn, precision=tp/(tp+fp), recall=tp/(tp+fn),
                             precision_ci95=np.quantile(t/(t+f), [.025,.975]).tolist(),
                             recall_ci95=np.quantile(t/(t+n), [.025,.975]).tolist())
    local = EXTRACTION_DIR
    local.mkdir(parents=True, exist_ok=True)
    (local / "sample.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    output = json.dumps(result, indent=2)
    (RESULTS_EXTRACTION / "extraction.json").write_text(output, encoding="utf-8")
    print(output)


def extract_record(record):
    """Extract the entities of one ruling's summary and full text.

    Returns: {'id', 'summary': entities, 'full_text': entities}.
    Calls: entities().
    Called by: extract_corpus(), in parallel worker processes.
    """
    rid, summary, full_text = record
    return {"id": rid, "summary": entities(summary), "full_text": entities(full_text)}


def extract_corpus():
    """Extract the entities of every ruling of the corpus, with 4 processes, and write them
    to dataset/raw/extraction/rulings.jsonl (written to a temporary file first, so a
    failed run leaves no half file).

    Calls: rulings() and extract_record().
    Called by: main(), for --corpus.
    """
    folder = EXTRACTION_DIR
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / "rulings.jsonl"
    with NamedTemporaryFile(dir=folder, mode="w", encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
        try:
            texts = ((r["id"], r.get("summary") or "", r.get("full_text") or "") for r in rulings())
            with Pool(processes=4) as pool:
                for record in pool.imap(extract_record, texts, chunksize=4):
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    temp.replace(destination)
    print(destination)


def main():
    """Command line: evaluate the extractor (--evaluate), extract the whole corpus
    (--corpus), one ruling (--ruling ID) or a text (--text).

    Calls: evaluate(), extract_corpus(), or rulings() and entities() for a single ruling
      or text.
    Called by: the command line (python scripts/extraction/extract.py, make extraction).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--corpus", action="store_true", help="write one local JSON record per ruling")
    mode.add_argument("--ruling", metavar="ID", help="extract from the entire summary and full text")
    mode.add_argument("--text", help="extract from a Portuguese text")
    args = parser.parse_args()
    if args.evaluate:
        evaluate()
    elif args.corpus:
        extract_corpus()
    elif args.text is not None:
        print(json.dumps(entities(args.text), indent=2, ensure_ascii=False))
    else:
        for r in rulings():
            if r["id"] == args.ruling:
                print(json.dumps({part: entities(r.get(part) or "") for part in ("summary", "full_text")},
                                 indent=2, ensure_ascii=False))
                return
        parser.error("Unknown ruling ID")


if __name__ == "__main__":
    main()

