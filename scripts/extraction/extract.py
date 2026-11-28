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
    rid, summary, full_text = record
    return {"id": rid, "summary": entities(summary), "full_text": entities(full_text)}


def extract_corpus():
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

