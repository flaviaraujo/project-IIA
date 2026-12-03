#!/usr/bin/env python3
"""Clean the texts of the rulings and remove what gives away the area of law.

The full text of a ruling starts with a header that names the court section
("Acordam na 1.ª Secção Criminal ..."), the lower court ("Juízo Local
Criminal de ..."), the case number and the judges, and it ends with the
judges' signatures. Each of these tells the area of law without reading the
case, so a classifier would learn them instead of the law. We cut the header
and the signatures, and mask case numbers, section names, court names and judges' names in the
whole text. Words that describe the case ("registo criminal", "acidente de
trabalho") are kept. Other scripts import the functions:

  from text.clean_text import clean_full_text, clean_summary, judge_names_re

Run on its own, it checks the cleaning on the whole corpus. It reads only
local files (no network):

  dataset/jtrp.json          the parsed corpus (see scripts/data/scrape_dgsi.py)
  dataset/jtrp_labels.csv    area-of-law labels (see scripts/data/labels.py)

and writes results/corpus/cleaning.json (how often each rule applies, leak words
before and after cleaning per label, empty texts; no text), plus a readable
summary on screen.

Usage (from the repository root):

  python scripts/text/clean_text.py                       # offline, ~5.5 GB of RAM
  python scripts/text/clean_text.py --show 277a8cf0       # print a ruling before/after
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import DATASET, RESULTS_CORPUS, ROOT

# ---- Header --------------------------------------------------------------- #
# The opening formula and the "Relatório" heading are always near the top;
# later matches are content (e.g. the decision "acordam em negar provimento").
HEAD_MAX = 3000
# "Relatório" only as a heading on its own line ("I. Relatório", "I – RELATÓRIO",
# "I.RELATÓRIO."), not "relatório pericial" or "relatório social" in a sentence.
REPORT_HEADING_RE = re.compile(
    r"^[ \t]*(?:[IVX1-9]+[ \t]*[.)\-–—:]*[ \t]*)?relat[óo]rio[ \t]*[.:]?[ \t]*$",
    re.IGNORECASE | re.MULTILINE)
# The opening formula up to its colon or line end: "Acordam, em conferência,
# na 1.ª Secção Criminal do Tribunal da Relação do Porto:".
ACORDAM_RE = re.compile(r"\bacord(?:am|a-se)\b[^:\n]*[:\n]", re.IGNORECASE)
# Lines of a header without heading or formula, e.g. "Processo n.º: ...",
# "Origem: ...", "Recorrente: AA", "Referência do documento: ...".
HEADER_LINE_RE = re.compile(
    r"^\s*(?:proc|apela|reclama|recurso|origem|tribuna|comarca|ju[íi]z|relator"
    r"|\d*\s*[.ºª]*\s*adjunt|recorrente|recorrid|refer[êe]ncia|autora?\b|r[ée]u\b"
    r"|nuipc|sec?[cç]+[ãa]o|\d\s*[.,]?\s*[ªº°]\s*sec|[_*\-–]+\s*$)",
    re.IGNORECASE)
# Place and date before the signatures: "Porto, 19/11/2024", "Porto, 21 de
# junho de 2023.", "Porto, data da assinatura electrónica", "Porto 28/09/2022",
# "Porto em 7.4.2022".
DATE_LINE_RE = re.compile(r"^[ \t]*Porto[ \t]*(?:,|em\b|\d)[^\n]{0,80}$", re.MULTILINE)
# A signature line: a name or "(acórdão assinado digitalmente)", short and
# without digits; footnotes ("[1] ...") are content and stop the signatures.
SIGNATURE_LINE_WORDS = 8

# ---- Masks (whole text) ----------------------------------------------------- #
# Case number (NUIPC), e.g. "999/20.0PWPRT.P1", "nº12847/06.0YYPRT-A",
# "4740/04.7 TBVFX", also cited without the number ("11.0JAFAR.E1.S1"): the
# letters say which police force or court opened the case (Portaria
# 1223-A/91), so "PW", "GB", "JA" mean criminal. The code starts with a
# letter, so amounts ("126.000EUR") and laws ("Lei n.º 5/2002") do not match.
# No \b before the number: "º" counts as a letter, so "nº12847" has none.
CASE_NUMBER_RE = re.compile(
    r"(?<![0-9/])\d{1,6}(?:\s*/\s*\d{2})?\.\d\s?[A-Z][A-Z0-9]?[A-Z]{2,5}\b(?:[-.][A-Z0-9]+)*")
# Areas named after a section: "Criminal", "(Social)", "Cível", "do Trabalho".
SECTION_AREA = r"\(?(?:social|criminal|c[íi]vel|do\s+trabalho)\b\)?"
# Numbered sections with their area, if any: "1.ª Secção Criminal", "5.ª Secção
# Judicial", "4ª Secção (Social)", "3,ª SEÇÃO" (the area too, or "1ª Secção
# Criminal" would leave "Criminal" behind).
NUMBERED_SECTION_RE = re.compile(
    r"\b\d\s*[.,]?\s*[ªº°]\s*sec?[cç]+[ãa]o\b(?:\s+judicial\b)?(?:\s*" + SECTION_AREA + ")?",
    re.IGNORECASE)
# Named sections: "Secção Social", "Secção Criminal", "Secção Cível".
NAMED_SECTION_RE = re.compile(
    r"\bsec?[cç]+[ãa]o\s+(?:judicial\s+)?" + SECTION_AREA, re.IGNORECASE)
# Courts whose name is one of our labels: "Juízo Local Criminal de Paredes" ->
# "Juízo de Paredes", also abbreviated ("JL Criminal", "Juízo Inst. Criminal").
# Family, commercial and enforcement courts are kept: their name says what the
# case is about, as a lawyer would read it. So is the investigating judge
# ("juiz de instrução criminal"), a role in criminal procedure, not a court.
COURT_RE = re.compile(
    r"\b(ju[íi]zos?|tribuna(?:l|is)|inst[âa]ncias?|jl|jc)\s+(?:(?:local|central)\s+)?"
    r"(?:crimina(?:l|is)|c[íi]ve(?:l|is)|do\s+trabalho"
    r"|(?:de\s+)?inst(?:\.|ru[çc][ãa]o)\s*criminal"
    r"|de\s+pequena\s+criminalidade|de\s+execu[çc][ãa]o\s+das\s+penas)\b",
    re.IGNORECASE)
# Invisible characters left over from the web pages.
ZERO_WIDTH_RE = re.compile("[​‌‍﻿]")
SPACES_RE = re.compile(r"[ \t ]+")
BLANK_LINES_RE = re.compile(r"\n\s*\n\s*\n+")
# Names are written with or without accents ("Nélson"/"Nelson"): we fold the
# names and let the regex accept every accent, so the text itself is not
# folded (folding 95 million words is slow).
FOLD = str.maketrans("áàâãäéèêëíìîïóòôõöúùûüçÁÀÂÃÄÉÈÊËÍÌÎÏÓÒÔÕÖÚÙÛÜÇ",
                     "aaaaaeeeeiiiiooooouuuucAAAAAEEEEIIIIOOOOOUUUUC")
ACCENTS = {"a": "[aáàâãä]", "e": "[eéèêë]", "i": "[iíìîï]", "o": "[oóòôõö]",
           "u": "[uúùûü]", "c": "[cç]"}

# ---- Checks --------------------------------------------------------------- #
# The header is short compared with the ruling (median full text 7,508 words,
# results/corpus/corpus_stats.json); losing more than this means a rule cut content.
MAX_REMOVED_SHARE = 0.5
# Leak words counted in the first characters, where the header used to be.
HEAD_CHECK = 1000
LEAK_WORDS = {
    "seccao": re.compile(r"\bsec?[cç]+[ãa]o\b", re.IGNORECASE),
    "criminal": re.compile(r"\bcriminal\b", re.IGNORECASE),
    "social": re.compile(r"\bsocial\b", re.IGNORECASE),
    "civel": re.compile(r"\bc[íi]vel\b", re.IGNORECASE),
    "trabalho": re.compile(r"\btrabalho\b", re.IGNORECASE),
}
MASKS = {
    "case_number": CASE_NUMBER_RE,
    "numbered_section": NUMBERED_SECTION_RE,
    "named_section": NAMED_SECTION_RE,
    "court": COURT_RE,
}
LABELS = ("civil", "criminal", "labour")


# --------------------------------------------------------------------------- #
# Cleaning (imported by other scripts)
# --------------------------------------------------------------------------- #

def normalise(text: str) -> str:
    """'d&#39;établissement' -> "d'établissement"; drops invisible characters.

    Returns: the text with HTML entities decoded and zero-width characters removed.
    Called by: clean_full_text() and clean_summary(), as the first cleaning step, and
      main(), to measure the texts before cleaning.
    """
    return ZERO_WIDTH_RE.sub("", html.unescape(text or ""))


def strip_header(text: str) -> tuple[str, str]:
    """Text after the header, and how its end was found.

    The end is the "Relatório" heading if there is one near the top, else the
    end of the opening formula ("Acordam ... :"), else the first line that is
    not a header line ("Processo n.º", "Origem:", ...). Returns (text, how)
    with how in "heading", "acordam", "lines", "none".

    Called by: clean_full_text(), to cut the header that names the court section and the
      judges, and main(), to count how each header end was found.
    """
    m = REPORT_HEADING_RE.search(text, 0, HEAD_MAX)
    if m:
        return text[m.end():], "heading"
    m = ACORDAM_RE.search(text, 0, HEAD_MAX)
    if m:
        return text[m.end():], "acordam"
    cut = 0
    for line in text.splitlines(keepends=True):
        if cut + len(line) > HEAD_MAX or (line.strip() and not HEADER_LINE_RE.match(line)):
            break
        cut += len(line)
    return text[cut:], "lines" if cut else "none"


def strip_signatures(text: str) -> tuple[str, int]:
    """Text without the signature lines after the last 'Porto, <date>'; returns (text, lines removed).

    The second and third judges sign by name but have no field of their
    own, so mask_judges does not know all of them.

    Called by: clean_full_text(), and main(), to count the lines removed.
    """
    dates = list(DATE_LINE_RE.finditer(text))
    if not dates:
        return text, 0
    lines = text[dates[-1].end():].splitlines(keepends=True)
    n = 0
    for line in lines:
        s = line.strip()
        if s and (s.startswith("[") or len(s.split()) > SIGNATURE_LINE_WORDS
                  or any(c.isdigit() for c in s)):
            break
        n += 1
    removed = sum(bool(line.strip()) for line in lines[:n])
    return text[:dates[-1].end()] + "\n" + "".join(lines[n:]), removed


def trie_regex(names: list[str]) -> str:
    """['ana lima', 'ana luz'] -> '[aá…]n[aá…]\\s+l(?:…)': one pass over the text for all names.

    Returns: the regular expression as a string.
    Calls: the nested build(), which turns the trie into the pattern.
    Called by: names_re().
    """
    trie: dict = {}
    for name in names:
        node = trie
        for ch in name:
            node = node.setdefault(ch, {})
        node[""] = {}

    def build(node: dict) -> str:
        """Turn one node of the trie into a regular expression, recursively for its
        children.

        Returns: the pattern of the node ('' for a leaf).
        Called by: trie_regex(), and by itself for each child.
        """
        alts = [(r"\s+" if ch == " " else ACCENTS.get(ch, re.escape(ch))) + build(sub)
                for ch, sub in sorted(node.items()) if ch]
        if not alts:
            return ""
        body = alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"
        return f"(?:{body})?" if "" in node else body

    return build(trie)


def judge_names(corpus: list[dict]) -> set[str]:
    """Folded names of the reporting judges: 'Nélson  Fernandes' -> 'nelson fernandes'.

    Returns: a set of names in lower case without accents.
    Called by: judge_names_re(); demo.prepare() and demo.analyse(), to mask the judges
      of a new ruling too; main(), for the statistics.
    """
    return {" ".join(r["judge_rapporteur"].split()).translate(FOLD).lower()
            for r in corpus if len((r.get("judge_rapporteur") or "").split()) >= 2}


def judge_names_re(corpus: list[dict]) -> re.Pattern:
    """Regex for the reporting judges of the corpus, with or without accents.

    The second and third judges sign too but have no field of their own;
    most of them are reporting judges in other rulings, so they are covered.

    Returns: a compiled regular expression.
    Calls: judge_names() and names_re().
    Called by: everything that cleans texts: main(), preprocess.load_corpus(),
      rulings.summaries() and zipf.main().
    """
    return names_re(judge_names(corpus))


def names_re(names: set[str]) -> re.Pattern:
    """Regex for folded names, matching them with any accents and case.

    Returns: a compiled regular expression.
    Calls: trie_regex(), so all names are matched in one pass.
    Called by: judge_names_re(), leak_measures() (for one judge) and demo.analyse().
    """
    # Names start with a capital ("Nélson", "NÉLSON"): checking that first
    # skips most positions of the text cheaply (4x faster, same matches).
    return re.compile(r"\b(?=[A-ZÀ-Ý])(?i:" + trie_regex(sorted(names)) + r")\b")


def mask_judges(text: str, judges_re: re.Pattern) -> tuple[str, int]:
    """Replace judges' names with a space; returns (text, number of names).

    Called by: mask_leaks().
    """
    return judges_re.subn(" ", text)


def mask_leaks(text: str, judges_re: re.Pattern, counts: Counter | None = None) -> str:
    """'Juízo Local Criminal de Paredes, proc. 606/10.0GBPRD' -> 'Juízo de Paredes, proc.'.

    Replaces with a space rather than a placeholder: how often a placeholder
    appears could itself tell the area. If counts is given, adds the number
    of replacements per rule.

    Returns: the masked text.
    Calls: mask_judges().
    Called by: clean_full_text() and clean_summary(), and main(), to count the
      replacements per rule.
    """
    hits = Counter()
    text, hits["case_number"] = CASE_NUMBER_RE.subn(" ", text)
    # Sections before courts: "Secção Criminal" is a section, not a court.
    text, hits["numbered_section"] = NUMBERED_SECTION_RE.subn(" ", text)
    text, hits["named_section"] = NAMED_SECTION_RE.subn(" ", text)
    text, hits["court"] = COURT_RE.subn(r"\1", text)
    text, hits["judge"] = mask_judges(text, judges_re)
    if counts is not None:
        counts.update(hits)
    text = SPACES_RE.sub(" ", text)
    return BLANK_LINES_RE.sub("\n\n", text).strip()


def clean_full_text(text: str, judges_re: re.Pattern) -> str:
    """Full text without header, signatures, case numbers, sections, label-named courts and judges ('' if empty).

    Calls: normalise(), strip_header(), strip_signatures() and mask_leaks(), in this
      order.
    Called by: preprocess.load_corpus() (every experiment), zipf.main(), demo.analyse()
      (a new ruling) and main() (the cleaning report).
    """
    return mask_leaks(strip_signatures(strip_header(normalise(text))[0])[0], judges_re)


def clean_summary(text: str, judges_re: re.Pattern) -> str:
    """Summary with the same masks; it has no header to cut ('' if empty).

    Calls: normalise() and mask_leaks().
    Called by: preprocess.load_corpus(), rulings.summaries() (topics and similarity),
      zipf.main(), demo.analyse() and main().
    """
    return mask_leaks(normalise(text), judges_re)


# --------------------------------------------------------------------------- #
# Checks on the corpus
# --------------------------------------------------------------------------- #

def leak_measures(text: str, judge: str) -> dict[str, bool]:
    """Which leaks a text still has: words near the top, masked patterns, own judge.

    Returns: {leak name: whether it was found}.
    Calls: names_re(), to look for the ruling's own judge.
    Called by: main(), before and after cleaning, to show that the cleaning removes the
      leaks.
    """
    head = text[:HEAD_CHECK]
    found = {f"head_{w}": bool(rx.search(head)) for w, rx in LEAK_WORDS.items()}
    found |= {k: bool(rx.search(text)) for k, rx in MASKS.items()}
    j = " ".join(judge.split()).translate(FOLD).lower()
    found["own_judge"] = bool(j) and bool(names_re({j}).search(text))
    return found


def share(n: int, total: int) -> float:
    """Returns: n / total rounded to 4 decimals (0 if total is 0).
    Called by: main(), for the shares in cleaning.json.
    """
    return round(n / total, 4) if total else 0.0


def main() -> None:
    """Check the cleaning on the whole corpus and write results/corpus/cleaning.json, or,
    with --show, print some rulings before and after cleaning.

    Calls: the cleaning steps (normalise(), strip_header(), strip_signatures(),
      mask_leaks()) one by one to count what each removes, clean_full_text() and
      clean_summary(), leak_measures() and share().
    Called by: the command line (python scripts/text/clean_text.py, make cleaning).
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", default="jtrp")
    ap.add_argument("--dataset-dir", type=Path, default=DATASET)
    ap.add_argument("--out", type=Path, default=RESULTS_CORPUS / "cleaning.json")
    ap.add_argument("--show", nargs="+", metavar="ID",
                    help="print these rulings (id prefix) before and after cleaning, write nothing")
    args = ap.parse_args()

    corpus_path = args.dataset_dir / f"{args.db}.json"
    labels_path = args.dataset_dir / f"{args.db}_labels.csv"
    if not corpus_path.exists():
        sys.exit(f"{corpus_path} not found: run scripts/data/scrape_dgsi.py first")
    if not labels_path.exists():
        sys.exit(f"{labels_path} not found: run scripts/data/labels.py first")

    t0 = time.monotonic()
    print(f"loading {corpus_path} ...", file=sys.stderr)
    with corpus_path.open(encoding="utf-8") as f:
        corpus = json.load(f)
    with labels_path.open(encoding="utf-8") as f:
        labels = {row["id"]: row["label"] for row in csv.DictReader(f)}
    judges_re = judge_names_re(corpus)

    if args.show:
        for r in corpus:
            if any(r["id"].startswith(p) for p in args.show):
                print(f"==== {r['id']} ({labels.get(r['id'], 'excluded')}) ====")
                print("---- before (first 1500 characters) ----")
                print(normalise(r.get("full_text"))[:1500])
                print("---- after ----")
                print(clean_full_text(r.get("full_text"), judges_re)[:1500])
                print("---- summary after ----")
                print(clean_summary(r.get("summary"), judges_re)[:800], "\n")
        return

    stats: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    # ---- 1. Clean every ruling and measure leaks before and after ---------- #
    header_end: Counter = Counter()
    header_examples: dict[str, list[str]] = defaultdict(list)
    mask_hits = {"full_text": Counter(), "summary": Counter()}
    mask_rulings = {"full_text": Counter(), "summary": Counter()}
    leaks = {f: defaultdict(lambda: defaultdict(Counter)) for f in ("full_text", "summary")}
    per_label: Counter = Counter()
    removed: list[tuple[float, str]] = []
    empty: dict[str, list[dict]] = {"full_text": [], "summary": []}
    signatures: Counter = Counter()                     # True = signature lines removed
    signature_lines = 0
    entities = 0
    for i, r in enumerate(corpus, 1):
        if i % 1000 == 0:
            print(f"cleaned {i}/{len(corpus)} rulings ({time.monotonic() - t0:.0f} s)",
                  file=sys.stderr)
        label = labels.get(r["id"], "excluded")
        per_label[label] += 1
        judge = r.get("judge_rapporteur") or ""
        entities += any(normalise(r.get(f)) != (r.get(f) or "") for f in ("full_text", "summary"))
        for field in ("full_text", "summary"):
            before = normalise(r.get(field))
            if not before.strip():
                empty[field].append({"id": r["id"], "label": label})
                continue
            if field == "full_text":
                body, how = strip_header(before)
                header_end[how] += 1
                if len(header_examples[how]) < 5:
                    header_examples[how].append(r["id"])
                body, n_signed = strip_signatures(body)
                signatures[bool(n_signed)] += 1
                signature_lines += n_signed
            else:
                body = before
            hits = Counter()
            after = mask_leaks(body, judges_re, hits)
            mask_hits[field].update(hits)
            mask_rulings[field].update(k for k, n in hits.items() if n)
            if field == "full_text":
                removed.append((1 - len(after) / len(before), r["id"]))
            for when, text in (("before", before), ("after", after)):
                for k, found in leak_measures(text, judge).items():
                    leaks[field][label][k][when] += found

    # ---- Checks ------------------------------------------------------------ #
    too_much = [i for s, i in removed if s > MAX_REMOVED_SHARE]
    if too_much:
        raise RuntimeError(f"{len(too_much)} full texts lost more than {MAX_REMOVED_SHARE:.0%} "
                           f"when cleaned, e.g. {too_much[:5]}: does a header rule cut content? "
                           f"look with --show")
    left = {(f, k) for f in leaks for lab in leaks[f] for k in MASKS
            if leaks[f][lab][k]["after"]}
    if left:
        raise RuntimeError(f"masked patterns still found after cleaning {sorted(left)}: "
                           f"masking one pattern created another?")

    # ---- 2. Write ---------------------------------------------------------- #
    shares = sorted(s for s, _ in removed)
    stats["rules"] = {
        "header_end": "'Relatório' heading in the first {0} characters, else end of the "
                      "'Acordam ...' formula, else leading header lines".format(HEAD_MAX),
        "signatures": "short lines without digits after the last 'Porto, <date>' line",
        "masked": {k: rx.pattern for k, rx in MASKS.items()}
                  | {"judge": "names of the reporting judges of the corpus"},
        "replacement": "a space (courts keep their first word: 'Juízo de Paredes')",
    }
    stats["rulings"] = len(corpus)
    stats["rulings_per_label"] = dict(per_label.most_common())
    stats["judge_names"] = len(judge_names(corpus))
    stats["html_entities_or_invisible_characters"] = entities
    stats["header_end"] = {how: {"rulings": n, "examples": header_examples[how]}
                           for how, n in header_end.most_common()}
    stats["signatures"] = {"rulings": signatures[True], "lines": signature_lines,
                           "no_signature_found": signatures[False]}
    stats["removed_share_full_text"] = {
        "median": round(statistics.median(shares), 4),
        "p90": round(shares[int(0.9 * (len(shares) - 1))], 4),
        "max": round(shares[-1], 4),
        "max_id": max(removed)[1],
    }
    stats["masks"] = {f: {k: {"replacements": mask_hits[f][k], "rulings": mask_rulings[f][k]}
                          for k in (*MASKS, "judge")} for f in mask_hits}
    # Share of rulings per label that contain each leak, before -> after.
    stats["leaks"] = {
        f: {lab: {k: {w: share(c[w], per_label[lab] - sum(e["label"] == lab for e in empty[f]))
                      for w in ("before", "after")}
                  for k, c in leaks[f][lab].items()}
            for lab in (*LABELS, "excluded") if lab in leaks[f]}
        for f in leaks
    }
    stats["empty"] = {f: {"rulings": len(e), "list": e} for f, e in empty.items()}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # ---- Readable summary -------------------------------------------------- #
    def rel(p: Path) -> Path:
        """Returns: the path relative to the repository root, for the printed messages.
        Called by: main().
        """
        return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p

    rs = stats["removed_share_full_text"]
    print(f"""
Rulings      {len(corpus)} ({', '.join(f'{k}: {n}' for k, n in per_label.most_common())})
Header end   {', '.join(f'{k}: {n}' for k, n in header_end.most_common())}
Signatures   removed in {signatures[True]} rulings ({signature_lines} lines), none found in {signatures[False]}
Removed      median {100 * rs['median']:.1f}%, p90 {100 * rs['p90']:.1f}%, max {100 * rs['max']:.1f}% ({rs['max_id']}) of each full text
Masked       full text: {', '.join(f"{k} {v['rulings']}" for k, v in stats['masks']['full_text'].items())} rulings
             summary:   {', '.join(f"{k} {v['rulings']}" for k, v in stats['masks']['summary'].items())} rulings
Entities     {entities} rulings with HTML entities or invisible characters
Empty        full text: {len(empty['full_text'])}, summary: {len(empty['summary'])}
Leaks in full text, share of rulings before -> after (head_* = first {HEAD_CHECK} characters)""")
    keys = [f"head_{w}" for w in LEAK_WORDS] + ["own_judge"]
    print(f"  {'':10}" + "".join(f"{k:>18}" for k in keys))
    for lab, ks in stats["leaks"]["full_text"].items():
        print(f"  {lab:10}" + "".join(
            f"{100 * ks[k]['before']:8.1f}% ->{100 * ks[k]['after']:5.1f}%" for k in keys))
    print(f"\nwritten to {rel(args.out)} in {time.monotonic() - t0:.0f} s")


if __name__ == "__main__":
    main()
