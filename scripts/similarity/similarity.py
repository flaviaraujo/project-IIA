"""Retrieve earlier rulings from the development collection and evaluate human P@5."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import RESULTS_SIMILARITY, SIMILARITY
from text.rulings import STOP, rows, summaries

MANIFEST = SIMILARITY / "queries.csv"
FIELDS = ["query_id", "query_url", "rank", "result_id", "result_url", "cosine"]
SEED = 42
BOOTSTRAP = 2000


class Search:
    def __init__(self, docs):
        """Build the search index: TF-IDF of word unigrams and bigrams, fitted on the
        development summaries only, over all summaries.

        Called by: main(), demo.prepare() and cost.bench_similarity(), which each create
          one Search.
        """
        self.docs = sorted(docs, key=lambda d: d["id"])
        self.index = {d["id"]: i for i, d in enumerate(self.docs)}
        vec = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words=STOP,
                              ngram_range=(1, 2), token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
        vec.fit(d["summary"] for d in self.docs if d["split"] == "dev")
        self.matrix = vec.transform(d["summary"] for d in self.docs)

    def retrieve(self, query, k):
        """Find the k summaries most similar to a query by cosine similarity, keeping only
        development rulings decided before the query and from other proceedings.

        Returns: a list of result rows (query, rank, result id, URL, cosine).
        Called by: prepare(), for the judging sheet, main(), for --query, and
          cost.bench_similarity().
        """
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
    """Draw 20 test queries (seed 42) and write their top 5 results to the judging sheet,
    annotation/similarity/queries.csv; refuses to overwrite a sheet that already has
    judgements.

    Calls: Search.retrieve() and rows() (rulings.py).
    Called by: main(), for --prepare.
    """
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


def agreement(votes):
    """Cohen's kappa on the pairs judged independently by two judges (first round only).

    Returns: number of pairs, observed and chance agreement, kappa and disagreements, or
      None.
    Called by: evaluate().
    """
    pairs = [(r[min(r)], r[max(r)]) for r in votes.values() if len(r) == 2]
    if not pairs:
        return None
    observed = sum(a == b for a, b in pairs) / len(pairs)
    p_a = sum(a for a, _ in pairs) / len(pairs)
    p_b = sum(b for _, b in pairs) / len(pairs)
    chance = p_a * p_b + (1 - p_a) * (1 - p_b)
    kappa = (observed - chance) / (1 - chance) if chance < 1 else None
    return {"pairs": len(pairs), "observed": round(observed, 3), "chance": round(chance, 3),
            "kappa": None if kappa is None else round(kappa, 3),
            "disagreements": sum(a != b for a, b in pairs)}


def evaluate(path):
    """Compute the precision at 5 of each query (majority vote; a deciding vote breaks
    ties), its mean with a 95% bootstrap interval over queries, and the agreement on the
    pairs judged twice; write results/similarity/precision_at_5.json.

    Calls: rows() (rulings.py) and agreement().
    Called by: main(), for --evaluate (make similarity).
    """
    expected = {(r["query_id"], r["rank"]): r["result_id"] for r in rows(MANIFEST)}
    votes, first_round = defaultdict(dict), defaultdict(dict)
    for r in rows(path):
        key = r["query_id"], r["rank"]
        judge = r["judge"].strip()
        if expected.get(key) != r["result_id"] or not judge or r["relevant"] not in {"0", "1"}:
            raise ValueError(f"Invalid or incomplete judgement at {key}")
        round_ = r.get("round") or "1"
        if (judge, round_) in votes[key]:
            raise ValueError(f"Duplicate judgement by {judge} at {key} in round {round_}")
        votes[key][judge, round_] = int(r["relevant"])  # a judge may also cast the deciding vote
        if round_ == "1":
            first_round[key][judge] = int(r["relevant"])
    if votes.keys() != expected.keys() or len(expected) != 100:
        raise ValueError("All 100 frozen query-result pairs need judgements")
    scores = defaultdict(list)
    for (qid, rank), ratings in votes.items():
        yes = sum(ratings.values())
        if 2 * yes == len(ratings):
            raise ValueError(f"Tied judgements for {qid} rank {rank}: "
                             "obtain a deciding vote (scripts/similarity/judging.py tiebreak)")
        scores[qid].append(int(2 * yes > len(ratings)))
    per_query = {qid: sum(v) / len(v) for qid, v in sorted(scores.items())}
    for qid, p in per_query.items():
        print(qid, f"P@5={p:.2f}")
    values = np.array(list(per_query.values()))
    boot = np.random.default_rng(SEED).choice(values, (BOOTSTRAP, len(values))).mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    mean = float(values.mean())
    print(f"Mean precision@5 = {mean:.3f} (95% bootstrap interval over queries {low:.3f}-{high:.3f})")
    agree = agreement(first_round)
    if agree:
        print(f"Agreement on {agree['pairs']} pairs judged twice: {agree['observed']:.3f} observed, "
              f"Cohen's kappa {agree['kappa']} (chance {agree['chance']:.3f})")
    judges = Counter(j for ratings in votes.values() for j, _ in ratings)
    own_tiebreaks = sum(1 for ratings in votes.values() for j, rnd in ratings
                        if rnd != "1" and (j, "1") in ratings)
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "judgements_file": str(Path(path).as_posix()),
        "queries": len(per_query), "pairs": len(expected),
        "judgements_per_judge": dict(sorted(judges.items())),
        "deciding_votes_by_a_tied_judge": own_tiebreaks,
        "mean_precision_at_5": round(mean, 3),
        "precision_at_5_ci95": [round(float(low), 3), round(float(high), 3)],
        "bootstrap_resamples": BOOTSTRAP,
        "criterion_rq4": {"threshold": 0.6, "met": mean >= 0.6},
        "agreement": agree,
        "per_query": {q: round(p, 2) for q, p in per_query.items()},
    }
    RESULTS_SIMILARITY.mkdir(parents=True, exist_ok=True)
    out = RESULTS_SIMILARITY / "precision_at_5.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(out)


def main():
    """Command line: show the similar rulings of one query (--query), write the judging
    sheet (--prepare) or evaluate the judgements (--evaluate).

    Calls: summaries() (rulings.py) and Search, prepare() or evaluate().
    Called by: the command line (python scripts/similarity/similarity.py ...).
    """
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

