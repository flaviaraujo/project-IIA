"""Retrieve earlier rulings from the development collection and evaluate human P@5."""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import SIMILARITY
from text.rulings import STOP, rows, summaries

MANIFEST = SIMILARITY / "queries.csv"
FIELDS = ["query_id", "query_url", "rank", "result_id", "result_url", "cosine"]


class Search:
    def __init__(self, docs):
        self.docs = sorted(docs, key=lambda d: d["id"])
        self.index = {d["id"]: i for i, d in enumerate(self.docs)}
        vec = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words=STOP,
                              ngram_range=(1, 2), token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
        vec.fit(d["summary"] for d in self.docs if d["split"] == "dev")
        self.matrix = vec.transform(d["summary"] for d in self.docs)

    def retrieve(self, query, k):
        scores = (self.matrix @ self.matrix[self.index[query["id"]]].T).tocoo()
        hits = sorted(zip(scores.row, scores.data), key=lambda pair: (-pair[1], pair[0]))
        found = []
        for j, score in hits:
            d = self.docs[j]
            if (d["split"] == "dev" and d["decision_date"] < query["decision_date"]
                    and d["group"] != query["group"]):
                found.append(dict(query_id=query["id"], query_url=query["url"], rank=len(found)+1,
                                  result_id=d["id"], result_url=d["url"], cosine=round(float(score), 6)))
                if len(found) == k:
                    break
        return found


def prepare(engine):
    queries = random.Random(42).sample([d for d in engine.docs if d["split"] == "test"], 20)
    results = [row for q in queries for row in engine.retrieve(q, 5)]
    if len(results) != 100:
        raise ValueError("Evaluation needs five eligible results for every query")
    if MANIFEST.exists() and any(r["judge"] or r["relevant"] for r in rows(MANIFEST)):
        raise ValueError("This sheet contains judgements. Save them before regenerating it.")
    with MANIFEST.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, FIELDS + ["judge", "relevant"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(MANIFEST)


def evaluate(path):
    expected = {(r["query_id"], r["rank"]): r["result_id"] for r in rows(MANIFEST)}
    votes = defaultdict(dict)
    for r in rows(path):
        key = r["query_id"], r["rank"]
        judge = r["judge"].strip()
        if expected.get(key) != r["result_id"] or not judge or r["relevant"] not in {"0", "1"}:
            raise ValueError(f"Invalid or incomplete judgement at {key}")
        if judge in votes[key]:
            raise ValueError(f"Duplicate judgement by {judge} at {key}")
        votes[key][judge] = int(r["relevant"])
    if votes.keys() != expected.keys() or len(expected) != 100:
        raise ValueError("All 100 frozen query-result pairs need judgements")
    scores = defaultdict(list)
    for (qid, rank), ratings in votes.items():
        yes = sum(ratings.values())
        if 2 * yes == len(ratings):
            raise ValueError(f"Tied judgements for {qid} rank {rank}: obtain a deciding vote")
        scores[qid].append(int(2 * yes > len(ratings)))
    for qid, values in sorted(scores.items()):
        print(qid, f"P@5={sum(values)/5:.2f}")
    print(f"Mean precision@5 = {sum(map(sum, scores.values())) / len(expected):.3f}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--query", help="ruling ID")
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--evaluate", type=Path, metavar="COMPLETED_CSV")
    cli.add_argument("-k", type=int, default=5)
    args = cli.parse_args()
    if args.evaluate:
        evaluate(args.evaluate)
        return
    engine = Search(summaries())
    if args.prepare:
        prepare(engine)
    else:
        if args.query not in engine.index or args.k < 1:
            cli.error("Supply an indexed ruling ID and a positive k")
        for hit in engine.retrieve(engine.docs[engine.index[args.query]], args.k):
            print(hit["rank"], hit["cosine"], hit["result_url"])


if __name__ == "__main__":
    main()

