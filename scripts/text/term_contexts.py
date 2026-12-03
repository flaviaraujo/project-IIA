#!/usr/bin/env python3
"""Where do some words appear? Share of development rulings of each area that
contain each word, and a few passages around it. Development set only.

Used to check the most informative terms listed by `classify.py cv`: a term
that comes from the template of one court section (a heading, a closing
mark, the way judges sign) rather than from the legal content would be a
leak of the label that clean_text.py did not remove.

Usage (from the repository root):

  python scripts/text/term_contexts.py Fim Mª Adjunto Dispositivo
  python scripts/text/term_contexts.py parecer --examples 5 --field summary
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from text.preprocess import LABELS, load_corpus


def main() -> None:
    """For each word given, print the share of development rulings of each area that
    contain it and a few passages around it, to tell legal content from a court's
    writing habits.

    Calls: load_corpus() (preprocess.py), for the cleaned development rulings.
    Called by: the command line (python scripts/text/term_contexts.py <words>).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("terms", nargs="+", help="words, case-sensitive (as in the term list)")
    ap.add_argument("--field", default="full_text", choices=["full_text", "summary"])
    ap.add_argument("--examples", type=int, default=3, help="passages per area (default: 3)")
    ap.add_argument("--width", type=int, default=70, help="characters on each side")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = [r for r in load_corpus() if r["split"] == "dev" and r[args.field]]
    per_label = Counter(r["label"] for r in dev)
    rng = random.Random(args.seed)
    for term in args.terms:
        rx = re.compile(rf"(?<![^\W\d_]){re.escape(term)}(?![^\W\d_])")
        hits = {lab: [] for lab in LABELS}
        for r in dev:
            m = rx.search(r[args.field])
            if m:
                hits[r["label"]].append((r, m))
        shares = ", ".join(f"{lab} {100 * len(hits[lab]) / per_label[lab]:.1f}%" for lab in LABELS)
        print(f"\n==== {term!r}: in {sum(len(h) for h in hits.values())} rulings ({shares})")
        for lab in LABELS:
            for r, m in rng.sample(hits[lab], min(args.examples, len(hits[lab]))):
                text = r[args.field]
                a, b = max(0, m.start() - args.width), min(len(text), m.end() + args.width)
                where = 100 * m.start() / max(1, len(text))
                snippet = (text[a:m.start()] + "[[" + m.group() + "]]" + text[m.end():b])
                print(f"  {lab:<8} {r['id'][:8]} at {where:3.0f}% | " + snippet.replace("\n", " / "))


if __name__ == "__main__":
    main()
