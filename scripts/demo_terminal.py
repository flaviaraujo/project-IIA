#!/usr/bin/env python3
"""Run the whole pipeline on one ruling and show it in colour in the terminal.

Same steps, models and numbers as scripts/demo.py (which writes a page for the
browser instead); this script only draws the result. The models come from
`python scripts/demo.py --prepare`. Colours are left out when the output is
not a terminal, with --no-color or when NO_COLOR is set.

Usage (from the repository root):

  python scripts/demo_terminal.py "https://www.dgsi.pt/jtrp.nsf/<view>/<id>?OpenDocument"
  python scripts/demo_terminal.py --file ruling.html
  python scripts/demo_terminal.py --id 78655a342c2f298080258d9500371f9b
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import textwrap
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/: paths and the stage packages
from demo import analyse, fetch, from_corpus, from_page, load_model, reliability

# Wide enough for the bars, narrow enough to read on a projector.
MAX_WIDTH = 100
BAR = 20                     # characters per half of a score bar
AREA_COLOUR = {"civil": "34", "criminal": "31", "labour": "32"}   # blue, red, green
USE_COLOUR = True


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def paint(text: str, *codes: str) -> str:
    """'CIVIL', '1', '34' -> bold blue 'CIVIL' (ANSI), or the text alone without colour.

    Returns: the coloured text.
    Called by: every formatting helper (bold(), dim(), area(), tag(), heading(),
      score_bar()) and show().
    """
    return f"\033[{';'.join(codes)}m{text}\033[0m" if USE_COLOUR and codes else text


def bold(t: str) -> str:
    """Returns: the text in bold.
    Calls: paint().
    Called by: heading() and show().
    """
    return paint(t, "1")


def dim(t: str) -> str:
    """Returns: the text in grey (dim).
    Calls: paint().
    Called by: heading(), note(), score_bar() and show().
    """
    return paint(t, "2")


def area(label: str | None, width: int = 0) -> str:
    """Returns: the name of an area of law in its colour, padded to `width` characters ('–'
      if there is none).
    Calls: paint().
    Called by: show().
    """
    if not label:
        return "–"
    return paint(label.ljust(width), "1", AREA_COLOUR.get(label, "0"))


def tag(label: str) -> str:
    """'civil' -> ' CIVIL ' on a blue background.

    Calls: paint().
    Called by: show(), for the predicted area.
    """
    code = str(int(AREA_COLOUR.get(label, "37")) + 10)
    return paint(f" {label.upper()} ", "1", "97", code)


def width() -> int:
    """Returns: the width of the output, the terminal's width up to MAX_WIDTH.
    Called by: wrap(), heading() and show().
    """
    return min(MAX_WIDTH, shutil.get_terminal_size((MAX_WIDTH, 30)).columns)


def wrap(text: str, indent: int = 5, first: str = "") -> str:
    """Returns: the text wrapped to the output width, with an indent.
    Calls: width().
    Called by: note() and show().
    """
    pad = " " * indent
    return textwrap.fill(text, width() - 1, initial_indent=first or pad, subsequent_indent=pad)


def heading(n: str, title: str) -> None:
    """Print the numbered heading of one step, followed by a line to the edge.

    Calls: paint(), bold(), dim() and width().
    Called by: show(), for each of the five steps.
    """
    line = "─" * max(4, width() - len(title) - 7)
    print(f"\n {paint(f' {n} ', '1', '97', '45')} {bold(title.upper())} {dim(line)}")


def note(text: str) -> None:
    """Print a grey note under a step, e.g. how reliable the step was in the evaluation.

    Calls: wrap() and dim().
    Called by: show().
    """
    print(dim(wrap(text, 5, "   ▸ ")))


def score_bar(v: float, top: float, label: str) -> str:
    """Bar centred on 0: negative to the left in grey, positive to the right in the area's colour.

    Returns: the bar as text.
    Calls: paint() and dim().
    Called by: show(), for the score of each area.
    """
    n = round(BAR * abs(v) / top) if top else 0
    if v < 0:
        left, right = " " * (BAR - n) + dim("█" * n), " " * BAR
    else:
        left, right = " " * BAR, paint("█" * n, AREA_COLOUR.get(label, "0")) + " " * (BAR - n)
    return f"{left}{dim('│')}{right}"


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def show(res: dict, rel: dict) -> None:
    """Print the whole analysis of a ruling in the terminal: header, cleaning, area of law,
    topics, cited provisions and similar rulings, each with its evaluation result.

    Calls: the formatting helpers (heading(), note(), wrap(), width(), paint(), bold(),
      dim(), area(), tag(), score_bar()).
    Called by: main().
    """
    w = width()
    title = " Ruling analysis · Tribunal da Relação do Porto "
    print("\n" + paint("╭" + title + "─" * max(0, w - len(title) - 2) + "╮", "1", "35"))
    print(f"   {bold('Case')} {res['case']}   {bold('Decided')} {res['date']}   "
          f"{bold('Rapporteur')} {res['rapporteur']}")
    if res["url"]:
        print(f"   {dim(res['url'])}")
    if res["summary"]:
        print(dim(wrap(" ".join(res["summary"].split())[:400] + " …", 3)))
    print(paint("╰" + "─" * (w - 2) + "╯", "1", "35"))

    # ---- 1. cleaning --------------------------------------------------------- #
    heading("1", "Cleaning")
    for part, (a, b) in res["words"].items():
        print(f"   {part.replace('_', ' '):<10} {a:>7,} → {b:>7,} words  {dim(f'(−{a - b:,})')}")
    note("removed before any model sees the text: header, signatures, case numbers, court sections, "
         "court names that contain the area, judges' names")

    # ---- 2. area of law ------------------------------------------------------ #
    heading("2", "Area of law")
    label, how = res["known"]
    pred = res["pred"]
    if pred is None:
        print(paint(f"   no {res['input'].replace('_', ' ')}: cannot classify", "1", "31"))
    else:
        verdict = ""
        if label:
            verdict = (paint("✓ correct", "1", "32") if label == pred else paint("✗ WRONG", "1", "31")) \
                + dim(f"   known: {label} ({how})")
        print(f"\n   {tag(pred)}   {verdict}\n")
        scores = res["scores"]
        top = max((abs(v) for v in scores.values()), default=1)
        for lab, v in scores.items():
            print(f"   {area(lab, 9)} {score_bar(v, top, lab)} {v:+.2f}")
        ranked = sorted(scores.values(), reverse=True)
        if len(ranked) > 1:
            print(f"\n   margin to the second area: {bold(f'{ranked[0] - ranked[1]:.2f}')}")
        if res["terms"]:
            print(wrap("  ".join(f"{t} {x:.2f}" for t, x in res["terms"]), 15, "   because of: "))
    a = rel.get("area")
    if a:
        note(f"test ({a['n']:,} unseen 2026 rulings): macro-F1 {a['f1']:.3f} "
             f"(95% CI {a['ci'][0]:.3f}–{a['ci'][1]:.3f}); "
             + ", ".join(f"{k} {v:.3f}" for k, v in a["per_class"].items()))

    # ---- 3. topics ----------------------------------------------------------- #
    heading("3", "Topics (civil rulings)")
    t = rel.get("topics", {})
    names = t.get("list", [])
    if res["topics"]:
        for i, share in res["topics"]:
            info = names[i] if i < len(names) else {"name": f"topic {i}", "terms": [], "interpretation": ""}
            bar = paint("█" * round(30 * share), AREA_COLOUR["civil"]) + dim("░" * (30 - round(30 * share)))
            print(f"   {bar} {100 * share:5.1f} %  {bold(info['name'])}")
            print(dim(wrap(", ".join(info["terms"]), 39)))
    elif pred and pred != "civil":
        print(dim("   topics were modelled for civil rulings only"))
    else:
        print(dim("   no topic: the summary shares no term with the topic model"))
    if t:
        note(f"NMF, {t['k']} topics on {t['n']:,} civil development summaries; mean coherence c_v {t['cv']:.3f}")

    # ---- 4. citations, dates, amounts ---------------------------------------- #
    heading("4", "Cited provisions, dates and amounts")
    for part, e in res["entities"].items():
        by_code = defaultdict(list)
        for c in e["citations"]:
            code, _, art = c.partition(":")
            by_code[code].append(art)
        print(f"   {bold(part.replace('_', ' '))}: {len(e['citations'])} provision{'' if len(e['citations']) == 1 else 's'}")
        for code, arts in sorted(by_code.items(), key=lambda kv: -len(kv[1])):
            print(wrap(", ".join(arts), 14, f"     {paint(code.ljust(8), '1', '36')} "))
        if e["dates"] or e["amounts_eur"]:
            print(dim(wrap(f"dates: {', '.join(e['dates']) or '–'}", 5)))
            print(dim(wrap(f"amounts (EUR): {', '.join(e['amounts_eur']) or '–'}", 5)))
    x = rel.get("extraction")
    if x:
        note(f"cited articles on {x['docs']} annotated test rulings: precision {x['precision']:.3f} "
             f"({x['precision_ci95'][0]:.3f}–{x['precision_ci95'][1]:.3f}), recall {x['recall']:.3f} "
             f"({x['recall_ci95'][0]:.3f}–{x['recall_ci95'][1]:.3f}); dates and amounts not evaluated")

    # ---- 5. similar rulings -------------------------------------------------- #
    heading("5", "Similar earlier rulings")
    if not res["similar"]:
        print(paint("   no summary, or no earlier ruling shares a word with it", "1", "31"))
    for i, s in enumerate(res["similar"], 1):
        n = round(10 * s["score"])
        bar = paint("█" * n, "35") + dim("░" * (10 - n))
        print(f"\n   {bold(str(i))}  {bar} {s['score']:.3f}   {s['date']}   {area(s['label'], 8)} {s['case']}")
        print(wrap(" ".join(s["summary"].split())[:220] + " …", 6))
        print(f"      {dim(s['url'])}")
    s = rel.get("similarity")
    note("TF-IDF summaries, cosine; earlier development rulings of other proceedings only; "
         + (f"precision@5 {s['p5']:.2f} (95% CI {s['ci'][0]:.2f}–{s['ci'][1]:.2f}) on {s['queries']} queries"
            if s else "relevance judging not yet scored"))
    print()


# --------------------------------------------------------------------------- #

def main() -> None:
    """Command line of the terminal demo: read a ruling from a dgsi.pt URL, a saved page or
    the corpus, analyse it and print the result.

    Calls: from demo.py: fetch(), from_page() or from_corpus(), load_model(), analyse()
      and reliability(); decode() (scrape_dgsi.py) for a saved page; show().
    Called by: the command line (python scripts/demo_terminal.py ...).
    """
    global USE_COLOUR
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("url", nargs="?", help="dgsi.pt address of a ruling")
    what.add_argument("--file", type=Path, help="a saved dgsi.pt ruling page")
    what.add_argument("--id", help="a ruling of the corpus")
    ap.add_argument("-k", type=int, default=5, help="similar rulings to show (default: 5)")
    ap.add_argument("--no-color", action="store_true", help="plain text")
    args = ap.parse_args()
    USE_COLOUR = sys.stdout.isatty() and not args.no_color and not os.environ.get("NO_COLOR")

    m = load_model()
    if args.url:
        rec = fetch(args.url)
    elif args.file:
        from data.scrape_dgsi import decode
        rec = from_page(decode(args.file.read_bytes()))
    else:
        rec = from_corpus(args.id)
    show(analyse(rec, m, args.k), reliability())


if __name__ == "__main__":
    main()
