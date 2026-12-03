"""Compare civil-summary NMF topics by development-set coherence and silhouette."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import FIG_DIR, GEN_DIR, RESULTS_TOPICS
from text.rulings import STOP, summaries

# Descriptions from inspection of the three representative development rulings.
# Key by terms so a new fit cannot silently inherit names by component number.
REVIEW = {
    ("prova", "matéria"): ("Review of factual findings", "The appeals ask when the court may expand the findings of fact and reassess recorded evidence."),
    ("dano", "lesado"): ("Compensation for personal injury", "The examples value functional impairment and distinguish economic loss from non-pecuniary harm."),
    ("insolvência", "cire"): ("Insolvency estates and liability", "The rulings distinguish estate debts from pre-insolvency claims and consider responsibility for insolvency."),
    ("exoneração", "passivo"): ("Personal debt discharge", "The cases ask how much income an insolvent debtor can retain for living expenses."),
    ("execução", "executivo"): ("Enforcement and debtor defences", "The examples concern enforceable titles, attachment of debts and set-off in opposition proceedings."),
    ("bens", "inventário"): ("Division of marital assets", "The cases trace which spouse or common estate paid a debt and what compensation follows on division."),
    ("criança", "parentais"): ("Parental responsibility and residence", "The examples concern residence arrangements and provisional decisions in the child's best interests."),
    ("pedido", "causa"): ("Admissibility of civil claims", "This broad procedural topic covers res judicata, counterclaims and standing."),
    ("arrendamento", "contrato"): ("Leases and renewal notices", "The cases consider whether a landlord's communication effectively ends, renews or changes a lease."),
    ("prazo", "prescrição"): ("Limitation of loan instalments", "All three examples consider the five-year limitation period for repayments of principal with interest."),
    ("propriedade", "prédio"): ("Condominium ownership and governance", "The examples concern acquisition of a unit, the administrator's powers and owners' assemblies."),
    ("contrato", "incumprimento"): ("Contract performance and remedies", "The examples concern contractor delay, breach of a promise to sell and entitlement to a brokerage fee."),
}

def window_counts(texts, vocabulary, width=110):
    """Boolean co-occurrences in all windows, including one per short document.

    Returns: (matrix of the probability of each pair of words appearing in the same
      110-word window, {word: row}).
    Called by: main() and lda.main(), for the c_v of the top terms.
    """
    lookup = {w: i for i, w in enumerate(vocabulary)}
    counts = np.zeros((len(lookup), len(lookup)), dtype=np.int64)
    total = 0
    for words in texts:
        n = max(1, len(words) - width + 1)
        total += n
        events = np.zeros((n + 1, len(lookup)), dtype=np.int32)
        for i, word in enumerate(words):
            if word in lookup:
                col = lookup[word]
                events[max(0, i - width + 1), col] += 1
                events[min(n, i + 1), col] -= 1
        windows = csr_matrix((events[:-1].cumsum(axis=0) > 0).astype(np.int32))
        counts += (windows.T @ windows).toarray()
    return counts / total, lookup


def coherence(words, probabilities, lookup):
    """c_v coherence of one topic: NPMI between its top words in the sliding windows,
    compared by cosine similarity with the whole topic, as defined by Roder et al.

    Returns: the c_v of the topic.
    Called by: main(), for each NMF topic, and lda.main(), for each LDA topic.
    """
    idx = [lookup[w] for w in words]
    joint = probabilities[np.ix_(idx, idx)]
    marginal = joint.diagonal()
    # NPMI context vectors, gamma=1, one-set segmentation and cosine.
    safe = np.maximum(joint, 1e-12)
    vectors = np.log(safe / np.outer(marginal, marginal)) / -np.log(np.minimum(safe, 1-1e-12))
    np.fill_diagonal(vectors, 1)
    centre = vectors.sum(axis=0)
    return float(np.mean(normalize(vectors) @ centre / max(np.linalg.norm(centre), 1e-12)))


def topic_contributions(model, documents):
    """Scale document weights to the contributions of unit-norm components.

    Returns: a matrix with one row per document and one column per topic.
    Called by: main(), to assign rulings and compute the yearly shares, and
      demo.analyse(), for the topics of a new ruling.
    """
    return model.transform(documents) * np.linalg.norm(model.components_, axis=1)


def dominant_topics(weights):
    """Returns: for each document, the topic with the largest contribution (-1 if all are
      zero).
    Called by: main(), for the silhouette and the representative rulings.
    """
    return np.where(weights.sum(axis=1) > 0, weights.argmax(axis=1), -1)


def main():
    """Fit NMF on TF-IDF of the civil development summaries for 5, 8, 12 and 16 topics,
    score each with c_v and silhouette, keep 12, and write results/topics/topics.json,
    the topic tables and the yearly figure.

    Calls: summaries() (rulings.py), window_counts(), coherence(), topic_contributions()
      and dominant_topics().
    Called by: the command line (python scripts/topics/topics.py, make topics).
    """
    docs = [r for r in summaries() if r["label"] == "civil"]
    dev = np.array([r["split"] == "dev" for r in docs])
    tfidf = TfidfVectorizer(stop_words=STOP, token_pattern=r"(?u)\b[^\W\d_]{3,}\b",
                            min_df=5, max_df=.75, sublinear_tf=True)
    train = tfidf.fit_transform(r["summary"] for r, use in zip(docs, dev) if use)
    terms = tfidf.get_feature_names_out()
    models, rankings = {}, {}
    silhouettes, assigned_counts = {}, {}
    for k in (5, 8, 12, 16):
        model = NMF(n_components=k, init="nndsvda", random_state=42, max_iter=500)
        model.fit(train)
        models[k] = model
        rankings[k] = [terms[v.argsort()[::-1][:8]].tolist() for v in model.components_]
        labels = dominant_topics(topic_contributions(model, train))
        assigned = labels >= 0
        assigned_counts[k] = int(assigned.sum())
        n_groups = np.unique(labels[assigned]).size
        silhouettes[k] = (float(silhouette_score(train[assigned], labels[assigned], metric="cosine"))
                          if 1 < n_groups < assigned_counts[k] else None)
    words = sorted({w for topics in rankings.values() for topic in topics for w in topic})
    analyse = tfidf.build_analyzer()
    probs, lookup = window_counts((analyse(r["summary"]) for r, use in zip(docs, dev) if use), words)
    scores = {k: [coherence(topic, probs, lookup) for topic in topics] for k, topics in rankings.items()}
    means = {k: float(np.mean(s)) for k, s in scores.items()}
    k = max(means, key=means.get)
    weights = topic_contributions(models[k], tfidf.transform(r["summary"] for r in docs))
    shares = normalize(weights, norm="l1")
    labels = dominant_topics(weights)
    topics = []
    for i, words in enumerate(rankings[k]):
        ids = np.flatnonzero((labels == i) & dev)
        best = sorted(ids, key=lambda j: (-weights[j, i], docs[j]["id"]))[:3]
        name, interpretation = REVIEW.get(tuple(words[:2]), ("Awaiting review", ""))
        topics.append(dict(name=name, interpretation=interpretation, terms=words, cv=scores[k][i], examples=[
            {key: docs[j][key] for key in ("id", "case_number", "url")} for j in best]))
    years = sorted({r["decision_date"][:4] for r in docs})
    yearly = {}
    for year in years:
        selected = [j for j, r in enumerate(docs) if r["decision_date"].startswith(year) and labels[j] >= 0]
        yearly[year] = shares[selected].mean(axis=0).tolist()
    out = dict(development=int(dev.sum()), civil_summaries=len(docs), unassigned=int((labels < 0).sum()),
               candidate_mean_cv=means, candidate_mean_silhouette=silhouettes,
               candidate_assigned=assigned_counts, selected_k=k, topics=topics, yearly_mean_share=yearly)
    (RESULTS_TOPICS / "topics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    table = []
    for topic in topics:
        links = [r"\href{" + e["url"] + "}{" + e["case_number"] + "}"
                 for e in topic["examples"][:2]]
        table.append(topic["name"] + " & " + ", ".join(topic["terms"][:3]) + " & "
                     + r"\newline ".join(links) + r" \\[2pt]")
    (GEN_DIR / "civil_topics.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, topic in enumerate(topics):
        ax.plot(years, [100 * yearly[y][i] for y in years], marker=".", label=topic["name"])
    ax.set(xlabel="Decision year (2026 through October)", ylabel="Mean topic weight (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "civil_topics.pdf")
    # LDA column from lda.py (run first by `make topics`); "--" when missing.
    lda_path = RESULTS_TOPICS / "lda.json"
    lda = json.loads(lda_path.read_text(encoding="utf-8"))["mean_cv"] if lda_path.exists() else {}
    selection_rows = []
    for candidate in means:
        silhouette = silhouettes[candidate]
        separation = f"{silhouette:.4f}" if silhouette is not None else "undefined"
        lda_cv = f"{lda[str(candidate)]:.4f}" if str(candidate) in lda else "--"
        selection_rows.append(f"{candidate} & {means[candidate]:.4f} & {separation} & {lda_cv}" + r" \\")
        print(f"k={candidate:2d}  mean c_v={means[candidate]:.4f}  cosine silhouette={separation}"
              f"  assigned={assigned_counts[candidate]}")
    (GEN_DIR / "tab_topic_selection.tex").write_text("\n".join(selection_rows) + "\n", encoding="utf-8")
    print(f"Selected k={k} by mean c_v")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

