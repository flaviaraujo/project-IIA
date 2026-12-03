"""Check our c_v (topics.py) against gensim's CoherenceModel(coherence="c_v").

Optional, not part of `make results`: gensim has no build for the project's
Python 3.14, so the check runs in two steps and two environments.

  1. Project environment: write the tokenised civil development summaries,
     with the same analyser as topics.py, to dataset/raw/ (not in git).
         python scripts/topics/check_cv_gensim.py export
  2. Separate environment (Python 3.12, requirements-gensim.txt):
         python scripts/topics/check_cv_gensim.py check

The check scores the 12 NMF topics of results/topics/topics.json and every
LDA topic of results/topics/lda.json, and writes results/topics/cv_gensim.json.

It runs gensim twice. As released, gensim's WordOccurrenceAccumulator slides
its window incrementally and marks the word that leaves the window as absent
even when the same word occurs again inside the window, so words repeated
within 110 tokens are undercounted and c_v comes out lower. With that step
replaced by an exact count of each window ("exact windows"), gensim gives the
same values as topics.py, which a brute-force count of the windows confirms.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import RAW, RESULTS_TOPICS

TOKENS = RAW / "topics_tokens.json"   # derived from ruling texts: never committed


def export():
    """Tokenise the civil development summaries exactly as topics.py does and save them to
    dataset/raw/topics_tokens.json, for the gensim environment (step 1).

    Calls: summaries() (rulings.py).
    Called by: the command line (`check_cv_gensim.py export`, make check-cv).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from text.rulings import STOP, summaries

    # Same analyser as topics.py (and lda.py): lower case, STOP, letters only, 3+ characters.
    analyse = TfidfVectorizer(stop_words=STOP, token_pattern=r"(?u)\b[^\W\d_]{3,}\b").build_analyzer()
    texts = [analyse(r["summary"]) for r in summaries() if r["label"] == "civil" and r["split"] == "dev"]
    TOKENS.parent.mkdir(parents=True, exist_ok=True)
    TOKENS.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(texts)} tokenised summaries to {TOKENS}")


def check():
    """Score the NMF and LDA topics with gensim's c_v, as released and with exact window
    counts, and compare them with our values; write results/topics/cv_gensim.json (step
    2, gensim environment).

    Calls: the nested score() and exact_window().
    Called by: the command line (`check_cv_gensim.py check`, make check-cv).
    """
    import gensim
    import numpy as np
    from gensim.corpora import Dictionary
    from gensim.models.coherencemodel import CoherenceModel

    texts = json.loads(TOKENS.read_text(encoding="utf-8"))
    dictionary = Dictionary(texts)
    nmf = json.loads((RESULTS_TOPICS / "topics.json").read_text(encoding="utf-8"))
    lda = json.loads((RESULTS_TOPICS / "lda.json").read_text(encoding="utf-8"))
    sets = {f"NMF k={nmf['selected_k']}": nmf["topics"]}
    sets |= {f"LDA k={k}": topics for k, topics in lda["topics"].items()}

    out = {"gensim": gensim.__version__, "python": sys.version.split()[0],
           "documents": len(texts), "window_size": 110, "models": {}}
    from gensim.topic_coherence import text_analysis

    released = text_analysis.WordOccurrenceAccumulator._slide_window

    def exact_window(self, window, doc_num):
        """Replacement for gensim's WordOccurrenceAccumulator._slide_window: marks exactly
        the words present in the current window, instead of updating it incrementally
        (which drops a word that leaves the window while it still occurs inside it).

        Called by: gensim, during score(), when check() installs it.
        """
        self._uniq_words[:] = False
        self._uniq_words[np.unique(window)] = True

    def score(terms, slide):
        """Compute gensim's c_v of each topic with a given window function.

        Returns: one c_v per topic.
        Called by: check(), once with the released window function and once with
          exact_window().
        """
        text_analysis.WordOccurrenceAccumulator._slide_window = slide
        model = CoherenceModel(topics=terms, texts=texts, dictionary=dictionary,
                               coherence="c_v", window_size=110, processes=1)
        return [float(v) for v in model.get_coherence_per_topic()]

    differences = []
    for name, topics in sets.items():
        terms = [t["terms"] for t in topics]
        ours = [t["cv"] for t in topics]
        as_released, exact = score(terms, released), score(terms, exact_window)
        differences += [abs(a - b) for a, b in zip(ours, exact)]
        out["models"][name] = {"ours_mean": float(np.mean(ours)),
                               "gensim_released_mean": float(np.mean(as_released)),
                               "gensim_exact_windows_mean": float(np.mean(exact)),
                               "ours": ours, "gensim_released": as_released, "gensim_exact_windows": exact}
        print(f"{name:10s} ours {np.mean(ours):.4f}  gensim released {np.mean(as_released):.4f}"
              f"  gensim exact windows {np.mean(exact):.4f}")
    out["max_abs_topic_difference_exact_windows"] = float(max(differences))
    path = RESULTS_TOPICS / "cv_gensim.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"largest difference from ours, exact windows, over {len(differences)} topics: "
          f"{out['max_abs_topic_difference_exact_windows']:.2e}\nwrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["export", "check"])
    {"export": export, "check": check}[parser.parse_args().step]()
