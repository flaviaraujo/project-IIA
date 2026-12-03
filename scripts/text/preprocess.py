from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import CACHE_DIR, DATASET, GEN_DIR, RESULTS_CORPUS, ROOT, SCRIPTS  # noqa: F401
LABELS = ("civil", "criminal", "labour")
LABEL_NAMES = {"civil": "Civil", "criminal": "Criminal", "labour": "Labour"}
SPACY_MODEL = "pt_core_news_sm"

HEAD_WORDS = 1000


def log(msg: str) -> None:
    """Print a message with the time to stderr.

    Called by: load_corpus(), Lemmatizer.add() and main(), and imported by classify.py
      for its progress messages.
    """
    print(f"[{datetime.now():%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# Corpus: labelled rulings with split, group and cleaned texts (cached)
# --------------------------------------------------------------------------- #

def _read_csv(path: Path) -> dict[str, dict]:
    """Read a CSV with an id column.

    Returns: {id: row}.
    Called by: load_corpus(), for the labels and the split.
    """
    with path.open(encoding="utf-8", newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def load_corpus(db: str = "jtrp") -> list[dict]:
    """Every labelled ruling as {id, url, date, label, split, group, summary,
    full_text}, texts cleaned by clean_text.py. Unlabelled rulings are left
    out. The first call cleans the corpus (~3 min) and writes a cache.

    Returns: the list of labelled rulings.
    Calls: judge_names_re(), clean_full_text() and clean_summary() (clean_text.py) when
      the cache is missing or outdated; _read_csv() and log().
    Called by: main(), classify.Data (cross-validation and test), term_contexts.main(),
      demo.prepare() and demo.check().
    """
    corpus_path = DATASET / f"{db}.json"
    labels_path = DATASET / f"{db}_labels.csv"
    split_path = DATASET / f"{db}_split.csv"
    for p, how in ((corpus_path, "scripts/data/scrape_dgsi.py"), (labels_path, "scripts/data/labels.py"),
                   (split_path, "scripts/data/split.py")):
        if not p.exists():
            sys.exit(f"{p.relative_to(ROOT)} not found: run {how} first")

    h = hashlib.sha256()
    h.update((SCRIPTS / "text" / "clean_text.py").read_bytes())
    h.update(labels_path.read_bytes())
    h.update(split_path.read_bytes())
    st = corpus_path.stat()
    h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
    cache = CACHE_DIR / f"{db}_clean_{h.hexdigest()[:16]}.jsonl"
    if cache.exists():
        with cache.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    from text.clean_text import clean_full_text, clean_summary, judge_names_re

    log(f"cleaning the corpus once (cache: {cache.relative_to(ROOT)}) ...")
    t0 = time.monotonic()
    with corpus_path.open(encoding="utf-8") as f:
        corpus = json.load(f)
    labels, split = _read_csv(labels_path), _read_csv(split_path)
    judges_re = judge_names_re(corpus)
    out = []
    for i, r in enumerate(corpus, 1):
        lab = labels.get(r["id"], {}).get("label")
        if lab not in LABELS:
            continue
        s = split[r["id"]]
        out.append({"id": r["id"], "url": r.get("url", ""), "date": r.get("decision_date", ""),
                    "label": lab, "split": s["split"], "group": s["group"],
                    "summary": clean_summary(r.get("summary"), judges_re),
                    "full_text": clean_full_text(r.get("full_text"), judges_re)})
        if i % 2000 == 0:
            log(f"  cleaned {i}/{len(corpus)} ({time.monotonic() - t0:.0f} s)")
    del corpus
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for old in CACHE_DIR.glob(f"{db}_clean_*.jsonl"):
        old.unlink()
    tmp = cache.with_suffix(".part")
    with tmp.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(cache)
    log(f"{len(out)} labelled rulings cleaned in {time.monotonic() - t0:.0f} s")
    return out


def get_text(r: dict, field: str, head_words: int = HEAD_WORDS) -> str:
    """Text of one input: 'summary', 'full_text' or 'head' (first words of the full text).

    Returns: the text of that input.
    Called by: classify.py (Data.texts(), cmd_test(), embed()) and demo.py (prepare(),
      check(), analyse()), to choose the input of the classifier.
    """
    if field == "head":
        words = r["full_text"].split()
        return " ".join(words[:head_words])
    return r[field]


# --------------------------------------------------------------------------- #
# 1. Tokenisation
# --------------------------------------------------------------------------- #

TOKEN_RE = re.compile(r"""
    (?:arts?|n)\s?\.?\s?[ºª°](?![^\W\d_])                              
  | (?:arts?|n|als?|cfr|fls?|p[áa]gs?|ss)\.(?![^\W\d_])                
  | \d+\s?\.?\s?[ºª°](?![^\W\d_])                                     
  | \d+(?:[.,/:]\d+)*                                                  
  | [^\W\d_]+(?:-[^\W\d_]+)*                                           
""", re.IGNORECASE | re.VERBOSE)
ABBREVIATIONS = {"art": "art.º", "arts": "arts.º", "n": "n.º", "al": "al.", "als": "als.",
                 "cfr": "cfr.", "fl": "fls.", "fls": "fls.", "pág": "pág.", "pag": "pág.",
                 "págs": "pág.", "pags": "pág.", "ss": "ss."}
ORDINAL_RE = re.compile(r"(\d+)\s?\.?\s?([ºª°])")
NUMBER_RE = re.compile(r"\d")

CLITICS = {"se", "lhe", "lhes", "o", "a", "os", "as", "lo", "la", "los", "las", "no",
           "na", "nos", "nas", "me", "te", "vos", "mo", "ma", "to", "ta"}


def _norm_token(tok: str) -> list[str]:
    """One raw match -> normalised tokens ([] for numbers).

    Called by: tokenize(), for every raw token.
    """
    low = tok.lower()
    if low[0].isdigit():
        m = ORDINAL_RE.fullmatch(low)
        if m:                                           
            return [f"{m.group(1)}.{'ª' if m.group(2) == 'ª' else 'º'}"]
        return []                                       
    key = re.sub(r"[\s.ºª°]", "", low)
    if key != low and key in ABBREVIATIONS:
        return [ABBREVIATIONS[key]]
    if "-" in tok:
        parts = tok.split("-")
        if parts[-1].lower() in CLITICS:
            return [p for p in parts if p]
    return [tok]


def tokenize(text: str) -> list[str]:
    """Cased tokens of a text (step 1).

    Returns: the list of tokens, keeping legal references such as art.º and 483.º whole.
    Calls: _norm_token().
    Called by: Prep.prepare() and Prep.transform(), type_counts() and main().
    """
    out: list[str] = []
    for m in TOKEN_RE.finditer(text):
        out.extend(_norm_token(m.group()))
    return out


# --------------------------------------------------------------------------- #
# 3-5. Stopwords, stemming, lemmas
# --------------------------------------------------------------------------- #


LEGAL_STOPWORDS = frozenset("""
tribunal tribunais relação acórdão acórdãos acordam acorda autos recurso recursos
decisão decisões sentença sentenças processo processos artigo artigos art.º arts.º
n.º al. als. alínea alíneas cfr. fls. pág. ss. termos lei código diploma porto juiz
juíza juízes desembargador desembargadora desembargadores supra citado citada
referido referida presente presentes
""".split())

_NLTK: dict = {}


def nltk_resources() -> tuple[frozenset, object]:
    """(Portuguese stopwords, RSLP stemmer), loaded once; exits with the setup command if missing.

    Called by: Prep.map_type(), for the stopwords and stemming steps, and main(), to
      fail early if NLTK is missing.
    """
    if not _NLTK:
        try:
            from nltk.corpus import stopwords
            from nltk.stem import RSLPStemmer
            _NLTK["stop"] = frozenset(w.lower() for w in stopwords.words("portuguese"))
            _NLTK["stemmer"] = RSLPStemmer()
        except (ImportError, LookupError) as e:
            sys.exit("NLTK or its data is missing:\n"
                     "  pip install nltk\n  python -m nltk.downloader stopwords rslp\n"
                     f"({type(e).__name__}: {str(e).strip().splitlines()[0]})")
    return _NLTK["stop"], _NLTK["stemmer"]


class Lemmatizer:
    """Context-free lemmas from spaCy: each word form is lemmatised once and the
    result kept in dataset/raw/cache/lemmas_<model>.json for later runs."""

    def __init__(self, model: str = SPACY_MODEL):
        """Load the cached lemma table of the spaCy model, if there is one; spaCy itself is
        loaded only when a new word needs a lemma.

        Called by: lemmatizer(), which keeps one Lemmatizer per model.
        """
        self.model = model
        self.path = CACHE_DIR / f"lemmas_{model}.json"
        self.table: dict[str, str] = {}
        if self.path.exists():
            self.table = json.loads(self.path.read_text(encoding="utf-8"))
        self._nlp = None
        self.seconds = 0.0

    def add(self, words) -> None:
        """Lemmatise the words not yet in the table.

        Each word form is lemmatised once, out of context, and the table is saved to the
        cache.
        Calls: log().
        Called by: Prep.prepare(), before a lemma pipeline transforms the texts.
        """
        new = sorted({w for w in words if w not in self.table})
        if not new:
            return
        if self._nlp is None:
            try:
                import spacy
                self._nlp = spacy.load(self.model, disable=["parser", "ner"])
            except (ImportError, OSError) as e:
                sys.exit("spaCy or its Portuguese model is missing:\n"
                         f"  pip install spacy\n  python -m spacy download {self.model}\n"
                         f"({type(e).__name__}: {str(e).strip().splitlines()[0]})")
        log(f"  lemmatising {len(new):,} new word forms with spaCy ({self.model}) ...")
        t0 = time.monotonic()
        for w, doc in zip(new, self._nlp.pipe(new, batch_size=4000)):
            lemma = " ".join(t.lemma_ for t in doc).strip().lower()
            self.table[w] = lemma if lemma and " " not in lemma else w
        self.seconds += time.monotonic() - t0
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.table, ensure_ascii=False), encoding="utf-8")

    def __call__(self, w: str) -> str:
        """Returns: the lemma of a word form (the form itself if it is not in the table).
        Called by: Prep.map_type(), in the lemma pipelines.
        """
        return self.table.get(w, w)


_LEMMATIZERS: dict[str, Lemmatizer] = {}


def lemmatizer(model: str = SPACY_MODEL) -> Lemmatizer:
    """Return the Lemmatizer of a spaCy model, creating it once.

    Returns: the shared Lemmatizer.
    Called by: Prep.prepare() and Prep.map_type(), and main(), to know whether lemmas
      are available.
    """
    if model not in _LEMMATIZERS:
        _LEMMATIZERS[model] = Lemmatizer(model)
    return _LEMMATIZERS[model]


def _is_word(t: str) -> bool:
    """Words are stemmed/lemmatised; abbreviations ("n.º") and ordinals ("483.º") are not.

    Called by: Prep.map_type(), Prep.prepare() and main(), to leave abbreviations and
      ordinals out of stemming, lemmas and the minimum length.
    """
    return not (NUMBER_RE.search(t) or "." in t)


@dataclass(frozen=True)
class Prep:
    """One pipeline: tokens -> lower -> stop -> legal -> stem | lemma."""
    lower: bool = True
    stop: bool = True
    legal: bool = True
    norm: str = ""                 
    min_len: int = 2               

    @property
    def name(self) -> str:
        """Name of the pipeline, e.g. 'tokens+lower+stop'.

        Returns: the name, used as a key in the results and tables.
        Called by: main(), classify.py (cache keys, results, tables) and demo.prepare().
        """
        parts = ["tokens"]
        if self.lower:
            parts.append("lower")
        if self.stop:
            parts.append("stop")
        if self.legal:
            parts.append("legal")
        if self.norm:
            parts.append(self.norm)
        return "+".join(parts)

    def map_type(self, tok: str, cache: dict) -> str | None:
        """Cased token -> output token, or None if removed. Memoised in `cache`.

        Calls: nltk_resources() (stopwords, stemmer), lemmatizer() and _is_word().
        Called by: Prep.prepare(), Prep.transform() and vocabulary(), for every token.
        """
        if tok in cache:
            return cache[tok]
        t = tok.lower() if self.lower else tok
        out: str | None = t
        if len(t) < self.min_len and _is_word(t):
            out = None
        elif self.stop or self.legal or self.norm == "stem":
            stop, stemmer = nltk_resources()
            low = t.lower()
            if (self.stop and low in stop) or (self.legal and low in LEGAL_STOPWORDS):
                out = None
            elif self.norm == "stem" and _is_word(t):
                out = stemmer.stem(t)
        if out is not None and self.norm == "lemma" and _is_word(out):
            out = lemmatizer()(out)
            
            stop, _ = nltk_resources()
            if (self.stop and out in stop) or (self.legal and out in LEGAL_STOPWORDS):
                out = None
        cache[tok] = out
        return out

    def prepare(self, texts) -> None:
        """For lemma pipelines, lemmatise every word form of `texts` that will reach the lemmatiser.

        Calls: tokenize(), map_type() of a pipeline without lemmas, _is_word() and
          Lemmatizer.add().
        Called by: classify.Data.texts(), classify.cmd_test() and demo.prepare(), before
          transform(), so all word forms are lemmatised in one batch.
        """
        if self.norm != "lemma":
            return
        cache: dict = {}
        plain = Prep(self.lower, self.stop, self.legal, "")
        words = set()
        for text in texts:
            for tok in tokenize(text):
                t = plain.map_type(tok, cache)
                if t is not None and _is_word(t):
                    words.add(t)
        lemmatizer().add(words)

    def transform(self, texts, cache: dict | None = None) -> list[str]:
        """Texts -> pre-processed texts (tokens joined by spaces; the vectoriser
        splits on whitespace, so each text is tokenised only here).

        Returns: one pre-processed string per text.
        Calls: tokenize() and map_type().
        Called by: classify.Data.texts(), classify.cmd_test() and demo.prepare() and
          demo.vectorise(), to feed the TF-IDF vectoriser.
        """
        cache = {} if cache is None else cache
        out = []
        for text in texts:
            toks = (self.map_type(t, cache) for t in tokenize(text))
            out.append(" ".join(t for t in toks if t))
        return out


# Pipelines compared in the vocabulary table and in the ablation of classify.py.
STEPS = [
    Prep(lower=False, stop=False, legal=False),
    Prep(lower=True, stop=False, legal=False),
    Prep(lower=True, stop=True, legal=False),
    Prep(lower=True, stop=True, legal=True),
    Prep(lower=True, stop=True, legal=True, norm="stem"),
    Prep(lower=True, stop=True, legal=True, norm="lemma"),
]
PIPELINES = {p.name: p for p in STEPS}


# --------------------------------------------------------------------------- #
# Vocabulary table 
# --------------------------------------------------------------------------- #

def type_counts(texts) -> Counter:
    """Count the tokens of a list of texts.

    Returns: a Counter {token: number of occurrences}.
    Calls: tokenize().
    Called by: main(), so each pipeline is measured on the counts instead of the texts.
    """
    c: Counter = Counter()
    for t in texts:
        c.update(tokenize(t))
    return c


def vocabulary(counts: Counter, prep: Prep) -> tuple[int, int]:
    """(types, tokens) after `prep`, computed on the type counts (all steps are
    word-by-word, so this equals pre-processing every text).

    Calls: Prep.map_type().
    Called by: main(), for each row of the vocabulary table (Table 2).
    """
    cache: dict = {}
    kept: Counter = Counter()
    for tok, n in counts.items():
        out = prep.map_type(tok, cache)
        if out is not None:
            kept[out] += n
    return len(kept), sum(kept.values())


def num(n) -> str:
    """Returns: the number formatted for LaTeX, with thin spaces between the thousands.
    Called by: main(), for the vocabulary table.
    """
    return f"{int(n):,}".replace(",", "\\,")


def main() -> None:
    """Measure the vocabulary of the development set after each pre-processing step and
    write results/corpus/preprocessing.json and report/generated/tab_vocabulary.tex;
    with --show, print one ruling after every step.

    Calls: load_corpus(), nltk_resources(), lemmatizer(), type_counts(), vocabulary(),
      tokenize(), _is_word(), Prep.name, num() and log().
    Called by: the command line (python scripts/text/preprocess.py, make preprocess).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--db", default="jtrp")
    ap.add_argument("--show", metavar="ID", help="print one ruling (id prefix) after every step")
    ap.add_argument("--out", type=Path, default=RESULTS_CORPUS / "preprocessing.json")
    args = ap.parse_args()
    t_start = time.monotonic()
    corpus = load_corpus(args.db)
    nltk_resources()
    lemma_ok = True
    try:
        import spacy  
    except ImportError:
        lemma_ok = bool(lemmatizer().table)
        if not lemma_ok:
            log("spaCy not installed: the lemma row is skipped "
                f"(pip install spacy && python -m spacy download {SPACY_MODEL})")
    steps = [p for p in STEPS if p.norm != "lemma" or lemma_ok]

    if args.show:
        r = next((r for r in corpus if r["id"].startswith(args.show)), None)
        if r is None:
            sys.exit(f"no labelled ruling with id {args.show}...")
        text = r["summary"] or r["full_text"][:1500]
        print(f"==== {r['id']} ({r['label']}) ====\n{text}\n")
        for p in steps:
            p.prepare([text])
            print(f"---- {p.name} ----\n{p.transform([text])[0]}\n")
        return

    dev = [r for r in corpus if r["split"] == "dev"]
    log(f"{len(dev)} development rulings")
    result: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "rulings": len(dev), "spacy_model": SPACY_MODEL if lemma_ok else None,
                    "fields": {}}
    for field in ("summary", "full_text"):
        texts = [r[field] for r in dev if r[field]]
        t0 = time.monotonic()
        counts = type_counts(texts)
        tok_s = time.monotonic() - t0
        log(f"{field}: {len(texts)} texts, {sum(counts.values()):,} tokens, "
            f"{len(counts):,} types (tokenised in {tok_s:.0f} s)")
        rows = []
        for p in steps:
            t0 = time.monotonic()
            if p.norm == "lemma":
                
                cache: dict = {}
                plain = Prep(p.lower, p.stop, p.legal, "")
                lemmatizer().add({w for w in (plain.map_type(t, cache) for t in counts)
                                  if w and _is_word(w)})
            types, tokens = vocabulary(counts, p)
            rows.append({"pipeline": p.name, "types": types, "tokens": tokens,
                         "seconds": round(time.monotonic() - t0, 1)})
            log(f"  {p.name:<28} {types:>9,} types {tokens:>12,} tokens")
        first = rows[0]
        for row in rows:
            row["types_vs_tokens_step"] = round(row["types"] / first["types"], 4)
        result["fields"][field] = {"texts": len(texts), "tokenise_seconds": round(tok_s, 1),
                                   "steps": rows}

    # Example: the first development summary of each area, first 25 tokens.
    examples = {}
    for lab in LABELS:
        r = next(r for r in dev if r["label"] == lab and len(r["summary"].split()) > 25)
        text = " ".join(r["summary"].split()[:25])
        examples[lab] = {"id": r["id"], "input": text,
                         "steps": {p.name: p.transform([text])[0] for p in steps}}
  
    # the examples go to dataset/raw/, the JSON in results/ keeps only ids.
    result["examples_ids"] = {lab: e["id"] for lab, e in examples.items()}
    ex_path = DATASET / "raw" / "preprocessing_examples.json"
    ex_path.parent.mkdir(parents=True, exist_ok=True)
    ex_path.write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")


    use = {w: Counter() for w in LEGAL_STOPWORDS}
    per_label = Counter(r["label"] for r in dev)
    lower = Prep(lower=True, stop=False, legal=False)
    cache: dict = {}
    for r in dev:
        toks = {lower.map_type(t, cache) for t in tokenize(r["full_text"])}
        for w in LEGAL_STOPWORDS & toks:
            use[w][r["label"]] += 1
    result["legal_stopwords_document_share_full_text"] = {
        w: {lab: round(c[lab] / per_label[lab], 3) for lab in LABELS}
        for w, c in sorted(use.items(), key=lambda kv: -sum(kv[1].values()))}
    result["runtime_seconds"] = round(time.monotonic() - t_start, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- LaTeX table ------------------------------------------------------- #
    s, f = result["fields"]["summary"]["steps"], result["fields"]["full_text"]["steps"]
    names = {"tokens": "Tokenisation", "tokens+lower": "+ lower case",
             "tokens+lower+stop": "+ stopwords (NLTK)",
             "tokens+lower+stop+legal": "+ legal stopwords",
             "tokens+lower+stop+legal+stem": "+ stemming (RSLP)",
             "tokens+lower+stop+legal+lemma": "+ lemmas (spaCy), instead of stems"}
    lines = ["% Generated by scripts/text/preprocess.py -- do not edit by hand.",
             "\\begin{table}", "\\centering",
             "\\caption{Vocabulary of the development set after each pre-processing "
             "step: distinct terms (types) and tokens, summaries and full texts.}"
             "\\label{tab:vocabulary}",
             "\\begin{tabular}{|l|r|r|r|r|}", "\\hline",
             "& \\multicolumn{2}{c|}{Summaries} & \\multicolumn{2}{c|}{Full texts}\\\\",
             "Step & Types & Tokens & Types & Tokens\\\\", "\\hline"]
    for a, b in zip(s, f):
        lines.append(f"{names[a['pipeline']]} & {num(a['types'])} & {num(a['tokens'])} & "
                     f"{num(b['types'])} & {num(b['tokens'])}\\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    (GEN_DIR / "tab_vocabulary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n{'Step':<32}{'summary types':>15}{'tokens':>13}{'full-text types':>18}{'tokens':>15}")
    for a, b in zip(s, f):
        print(f"{a['pipeline']:<32}{a['types']:>15,}{a['tokens']:>13,}{b['types']:>18,}{b['tokens']:>15,}")
    ex = examples["civil"]
    print(f"\nExample ({ex['id'][:8]}): {ex['input']}")
    for name, out in ex["steps"].items():
        print(f"  {name:<30} {out}")
    print(f"\nwritten results/corpus/preprocessing.json, report/generated/tab_vocabulary.tex and "
          f"dataset/raw/preprocessing_examples.json in {result['runtime_seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()
