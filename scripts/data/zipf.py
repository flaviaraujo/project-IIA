#!/usr/bin/env python3
"""Check Zipf's law on the summaries and full texts of the corpus.

Zipf's law says that the frequency of a word is roughly inversely
proportional to its rank, f(r) ~ f(1) / r: on a log-log plot of frequency
against rank, a straight line with slope -1. We count the words of the
cleaned summaries and full texts (see scripts/text/clean_text.py) of all rulings,
fit the slope over a middle range of ranks and list the most frequent words.
The tokeniser is deliberately simple (lower case, letters only) and is not
the pre-processing used by the models. It reads only local files (no
network):

  dataset/jtrp.json          the parsed corpus (see scripts/data/scrape_dgsi.py)

and writes results/corpus/zipf.json (counts, slope, most frequent words; no text)
and report/figures/zipf.pdf (the log-log plot), plus a readable summary on
screen.

Usage (from the repository root):

  python scripts/data/zipf.py                   # offline, ~2 min, ~5.5 GB of RAM
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from math import log10
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # write files only, no window
# TrueType instead of the default Type 3 fonts, which Springer does not accept.
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import DATASET, FIG_DIR, RESULTS_CORPUS, ROOT
from text.clean_text import clean_full_text, clean_summary, judge_names_re

# Lower-case words of letters only, as word_tokenize + isalpha() in the
# practical classes: numbers ("483", "2024") and punctuation are dropped, so
# "n.º" gives "n" and "art.º" gives "art".
TOKEN_RE = re.compile(r"[a-záàâãéêíóôõúüç]+")
# Ranks used to fit the slope. Below 10 are the function words ("de", "a",
# "que"), which are far more frequent than the line; beyond 10,000 frequencies
# fall in steps (1, 2, 3 ...) and the many words seen once (hapax legomena)
# would dominate a least-squares fit. Same range for both fields.
FIT_FROM, FIT_TO = 10, 10_000
# Most frequent words kept in the JSON, to check what the head is made of.
TOP_N = 30
# Shares of all tokens taken up by the most frequent words.
HEAD_SIZES = (10, 100)
# A slope outside this range means the counting went wrong, not the law
# (natural-language corpora lie roughly between -0.7 and -1.5).
SLOPE_RANGE = (-2.5, -0.5)

FIELDS = {"summary": "summary", "full_text": "full text"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def fit_slope(freqs: list[int]) -> tuple[float, float, int]:
    """Frequencies sorted by rank -> (slope, intercept, last rank) of log10 f = a + b log10 r.

    Called by: describe(), for the slope reported in the paper.
    """
    last = min(FIT_TO, len(freqs))
    ranks = range(FIT_FROM, last + 1)
    xs = [log10(r) for r in ranks]
    ys = [log10(freqs[r - 1]) for r in ranks]
    slope, intercept = statistics.linear_regression(xs, ys)
    return slope, intercept, last


def describe(freq: Counter, n_rulings: int) -> dict:
    """Word counts of one field -> the numbers for the report.

    Returns: tokens, types, hapax share, share of the most frequent words, fitted slope
      and top words.
    Calls: fit_slope().
    Called by: main(), once for the summaries and once for the full texts.
    """
    freqs = sorted(freq.values(), reverse=True)
    tokens = sum(freqs)
    hapax = sum(1 for n in freqs if n == 1)
    slope, intercept, last = fit_slope(freqs)
    return {
        "rulings": n_rulings,
        "tokens": tokens,
        "types": len(freqs),
        "hapax": hapax,
        "hapax_share": round(hapax / len(freqs), 4),
        "head_share": {str(k): round(sum(freqs[:k]) / tokens, 4) for k in HEAD_SIZES},
        "fit": {"rank_from": FIT_FROM, "rank_to": last,
                "slope": round(slope, 3), "intercept": round(intercept, 3)},
        "top": [[w, n] for w, n in freq.most_common(TOP_N)],
    }


def plot(counts: dict[str, Counter], stats: dict, out_path: Path) -> None:
    """Log-log plot of frequency against rank, one line per field, with f(1)/r for reference.

    Called by: main(), to write report/figures/zipf.pdf (Fig. 1).
    """
    # Different markers and line styles, so that it reads in black and white.
    styles = {"summary": ("o", "-"), "full_text": ("s", "--")}
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for field, label in FIELDS.items():
        freqs = sorted(counts[field].values(), reverse=True)
        ranks = range(1, len(freqs) + 1)
        marker, line = styles[field]
        ax.loglog(ranks, freqs, marker=marker, linestyle=line, linewidth=0.9,
                  markersize=3, markevery=0.05, markerfacecolor="none",
                  label=f"{label} (slope {stats[field]['fit']['slope']:.2f})")
        ax.loglog(ranks, [freqs[0] / r for r in ranks], ":", color="grey", linewidth=0.8)
    ax.plot([], [], ":", color="grey", linewidth=0.8, label=r"$f(1)/r$ (Zipf)")
    ax.set_xlabel("rank")
    ax.set_ylabel("frequency")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # No creation date, so that a rerun gives the same file and no diff in git.
    fig.savefig(out_path, metadata={"CreationDate": None})
    plt.close(fig)


# --------------------------------------------------------------------------- #

def main() -> None:
    """Count the words of the cleaned summaries and full texts, check Zipf's law and write
    results/corpus/zipf.json and the figure.

    Calls: judge_names_re(), clean_summary() and clean_full_text() (text.clean_text) to
      clean the texts as in the experiments; describe() and plot().
    Called by: the command line (python scripts/data/zipf.py, make zipf).
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", default="jtrp")
    ap.add_argument("--dataset-dir", type=Path, default=DATASET)
    ap.add_argument("--out", type=Path, default=RESULTS_CORPUS / "zipf.json")
    ap.add_argument("--figure", type=Path, default=FIG_DIR / "zipf.pdf")
    args = ap.parse_args()

    corpus_path = args.dataset_dir / f"{args.db}.json"
    if not corpus_path.exists():
        sys.exit(f"{corpus_path} not found: run scripts/data/scrape_dgsi.py first")

    t0 = time.monotonic()
    stats: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    print(f"loading {corpus_path} ...", file=sys.stderr)
    with corpus_path.open(encoding="utf-8") as f:
        corpus = json.load(f)
    judges_re = judge_names_re(corpus)

    # ---- 1. Count words, one ruling at a time ------------------------------ #
    # Only the counts are kept, not the tokens, so memory stays at the corpus.
    counts = {field: Counter() for field in FIELDS}
    with_text = Counter()
    for i, r in enumerate(corpus, 1):
        texts = {"summary": clean_summary(r.get("summary") or "", judges_re),
                 "full_text": clean_full_text(r.get("full_text") or "", judges_re)}
        for field, text in texts.items():
            words = TOKEN_RE.findall(text.lower())
            if words:
                with_text[field] += 1
                counts[field].update(words)
        if i % 1000 == 0:
            print(f"counted {i}/{len(corpus)} rulings ({time.monotonic() - t0:.0f} s)",
                  file=sys.stderr)

    stats["tokeniser"] = TOKEN_RE.pattern
    stats["rulings"] = len(corpus)
    for field in FIELDS:
        stats[field] = describe(counts[field], with_text[field])

    # ---- Checks ------------------------------------------------------------ #
    for field in FIELDS:
        s = stats[field]
        if s["rulings"] > len(corpus) or s["types"] < FIT_TO:
            raise RuntimeError(f"{field}: {s['rulings']} rulings with words and {s['types']} "
                               f"types: is dataset/{args.db}.json complete?")
        if not SLOPE_RANGE[0] < s["fit"]["slope"] < SLOPE_RANGE[1]:
            raise RuntimeError(f"{field}: slope {s['fit']['slope']} outside {SLOPE_RANGE}: "
                               f"check the tokeniser and the cleaning")

    plot(counts, stats, args.figure)
    stats["seconds"] = round(time.monotonic() - t0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # ---- Readable summary -------------------------------------------------- #
    def rel(p: Path) -> Path:
        """Returns: the path relative to the repository root, for the printed messages.
        Called by: main().
        """
        return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p

    for field, label in FIELDS.items():
        s = stats[field]
        print(f"""
{label.capitalize():<14}{s['rulings']:,} rulings with words
  tokens      {s['tokens']:,}
  types       {s['types']:,}, of which {s['hapax']:,} seen once ({100 * s['hapax_share']:.1f}%)
  head        top 10 = {100 * s['head_share']['10']:.1f}% of tokens, top 100 = {100 * s['head_share']['100']:.1f}%
  slope       {s['fit']['slope']:.3f} (ranks {s['fit']['rank_from']}-{s['fit']['rank_to']:,}; Zipf: -1)
  top {TOP_N}      {', '.join(w for w, _ in s['top'])}""")
    print(f"\nwritten to {rel(args.out)} and {rel(args.figure)} in {stats['seconds']} s")


if __name__ == "__main__":
    main()
