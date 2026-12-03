"""Compare LDA with the NMF topics of topics.py on the same civil summaries.

Same development summaries, vocabulary rules, k values, top 8 terms and c_v
code as topics.py; LDA is fitted on word counts, as it models counts.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import RESULTS_TOPICS
from text.rulings import STOP, summaries
from topics.topics import coherence, window_counts

KS = (5, 8, 12, 16)


def main():
    """Fit LDA on word counts of the civil development summaries for 5, 8, 12 and 16
    topics, score the top 8 terms with the same c_v as NMF, and write
    results/topics/lda.json.

    Calls: summaries() (rulings.py), and window_counts() and coherence() (topics.py), so
      both models are scored by the same code.
    Called by: the command line (python scripts/topics/lda.py, make lda).
    """
    texts = [r["summary"] for r in summaries() if r["label"] == "civil" and r["split"] == "dev"]
    counts = CountVectorizer(stop_words=STOP, token_pattern=r"(?u)\b[^\W\d_]{3,}\b",
                             min_df=5, max_df=.75)
    matrix = counts.fit_transform(texts)
    terms = counts.get_feature_names_out()
    print(f"{len(texts)} civil development summaries, {len(terms)} terms")

    rankings = {}
    for k in KS:
        lda = LatentDirichletAllocation(n_components=k, learning_method="batch",
                                        max_iter=50, random_state=42)
        lda.fit(matrix)
        rankings[k] = [terms[v.argsort()[::-1][:8]].tolist() for v in lda.components_]

    words = sorted({w for topics in rankings.values() for topic in topics for w in topic})
    analyse = counts.build_analyzer()
    probs, lookup = window_counts((analyse(t) for t in texts), words)
    scores = {k: [coherence(topic, probs, lookup) for topic in topics] for k, topics in rankings.items()}
    means = {k: float(np.mean(s)) for k, s in scores.items()}

    for k in KS:
        print(f"\nk={k}: mean c_v {means[k]:.4f}")
        for topic, cv in zip(rankings[k], scores[k]):
            print(f"  {cv:.3f}  {' '.join(topic)}")

    RESULTS_TOPICS.mkdir(parents=True, exist_ok=True)
    out = RESULTS_TOPICS / "lda.json"
    out.write_text(json.dumps({
        "documents": len(texts), "terms": len(terms),
        "mean_cv": {str(k): means[k] for k in KS},
        "topics": {str(k): [dict(terms=t, cv=c) for t, c in zip(rankings[k], scores[k])] for k in KS},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
