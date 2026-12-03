#!/usr/bin/env python3
"""Run the whole pipeline on one ruling and show it as a page for the law firm.

The ruling is a dgsi.pt page (URL or saved HTML file) or a ruling of the
corpus (--id, e.g. a misclassified one from results/classification/errors.csv).
Its texts are cleaned as in the experiments (scripts/text/clean_text.py); the
area of law is predicted by the configuration chosen by cross-validation
(results/classification/cv.json); a civil ruling gets its topics from the NMF
model of scripts/topics/topics.py; citations, dates and amounts are extracted
from the raw texts (scripts/extraction/entities.py); and the most similar
earlier development rulings of other proceedings are retrieved as in
scripts/similarity/similarity.py. Each step shows how reliable it was in the
evaluation, read from results/.

--prepare fits the classifier, the topic model and the search index on the
development rulings only (the test set is not read), from local files:

  dataset/jtrp.json, dataset/jtrp_labels.csv, dataset/jtrp_split.csv
  results/classification/cv.json, results/topics/topics.json

and writes dataset/raw/models/demo.joblib. --check predicts the test set
again with it and compares the confusion matrix with
results/classification/test.json, to show it is the model of the paper.

The page is written to dataset/raw/demo/<id>.html and opened in the browser.
Both hold ruling texts and are not committed.

Usage (from the repository root):

  python scripts/demo.py --prepare                 # once, offline, a few minutes
  python scripts/demo.py --check                   # optional, offline
  python scripts/demo.py "https://www.dgsi.pt/jtrp.nsf/<view>/<id>?OpenDocument"
  python scripts/demo.py --file ruling.html        # a saved page, without network
  python scripts/demo.py --id 78655a342c2f298080258d9500371f9b
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
import time
import webbrowser
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/: paths and the stage packages
from paths import (DATASET, MODELS_DIR, RAW, RESULTS_CLASSIFICATION, RESULTS_EXTRACTION,
                   RESULTS_SIMILARITY, RESULTS_TOPICS, ROOT)

MODEL_PATH = MODELS_DIR / "demo.joblib"
PAGE_DIR = RAW / "demo"
# Terms of the ruling that pushed most towards the predicted area.
TOP_TERMS = 8
# Topics shown for a civil ruling, largest share first.
TOP_TOPICS = 3
# Citations printed per part in the terminal; the page shows all of them.
MAX_CITATIONS = 20
URL_ID_RE = re.compile(r"/([0-9a-f]{32})\?OpenDocument", re.I)
TERM_RE = re.compile(r"(\S+)\(([-\d.]+)\)")


def log(msg: str) -> None:
    """Print a message with the time to stderr.

    Called by: prepare() and fetch().
    """
    print(f"[{datetime.now():%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


def read_json(path: Path) -> dict | None:
    """Returns: the content of a JSON file, or None if it does not exist.
    Called by: reliability(), to read the evaluation results.
    """
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# --------------------------------------------------------------------------- #
# Models: classifier, topics and search index, fitted on the development rulings
# --------------------------------------------------------------------------- #

def prepare() -> None:
    """Fit the paper's classifier, the 12-topic NMF model and the search index on the
    development rulings only, check that the topics and the search vectoriser are the
    same as in the paper, and save everything to dataset/raw/models/demo.joblib.

    Calls: load_corpus() and get_text() (preprocess.py), make_vectorizer() and
      make_model() (classify.py), rulings() and summaries() (rulings.py), judge_names()
      (clean_text.py), Search (similarity.py) and log().
    Called by: main(), for --prepare (once, before the demo is used).
    """
    import joblib
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import TfidfVectorizer
    from threadpoolctl import threadpool_limits

    from classification.classify import make_model, make_vectorizer
    from similarity.similarity import Search
    from text.clean_text import judge_names
    from text.preprocess import PIPELINES, get_text, load_corpus
    from text.rulings import STOP, rulings, summaries

    t0 = time.monotonic()
    cv = json.loads((RESULTS_CLASSIFICATION / "cv.json").read_text(encoding="utf-8"))
    c, opts = cv["best"], cv["options"]
    prep = PIPELINES[c["prep"] if c["prep"] != "-" else cv["preprocessing"]["chosen"]]
    log(f"classifier: {c['input']} | {c['rep']} | {prep.name} | {c['model']} {json.dumps(c['params'])}")

    # ---- 1. classifier: development rulings only, as `classify.py test` ----- #
    src = "full_text" if c["input"] == "head" else c["input"]
    dev = [r for r in load_corpus() if r["split"] == "dev" and r[src].strip()]
    raw = [get_text(r, c["input"]) for r in dev]
    prep.prepare(raw)
    vec = make_vectorizer(c["rep"], opts["min_df"], opts["max_features"])
    X = vec.fit_transform(raw if c["rep"] == "char25" else prep.transform(raw))
    clf = make_model(c["model"], c["params"], opts["seed"]).fit(X, [r["label"] for r in dev])
    log(f"fitted on {len(dev)} development rulings, {X.shape[1]} features")

    # ---- 2. search index ---------------------------------------------------- #
    # Judges' names are masked in a new ruling too (L4 in clean_text.py).
    judges = judge_names(rulings())
    docs = summaries()
    engine = Search(docs)
    # Search keeps its vectoriser to itself; the same one is fitted here to turn
    # a new summary into a vector, and checked against the index.
    search_vec = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words=STOP,
                                 ngram_range=(1, 2), token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
    search_vec.fit(d["summary"] for d in engine.docs if d["split"] == "dev")
    diff = abs(search_vec.transform(d["summary"] for d in engine.docs) - engine.matrix).max()
    if diff > 1e-9:
        sys.exit(f"search vectoriser differs from similarity.py (max difference {diff})")
    log(f"search index: {len(engine.docs)} summaries, {len(judges)} judges' names")

    # ---- 3. topics: same settings and order as topics.py -------------------- #
    topics = json.loads((RESULTS_TOPICS / "topics.json").read_text(encoding="utf-8"))
    civil = [d["summary"] for d in docs if d["label"] == "civil" and d["split"] == "dev"]
    topic_vec = TfidfVectorizer(stop_words=STOP, token_pattern=r"(?u)\b[^\W\d_]{3,}\b",
                                min_df=5, max_df=.75, sublinear_tf=True)
    train = topic_vec.fit_transform(civil)
    with threadpool_limits(limits=1):
        nmf = NMF(n_components=topics["selected_k"], init="nndsvda", random_state=42,
                  max_iter=500).fit(train)
    terms = topic_vec.get_feature_names_out()
    ours = [terms[v.argsort()[::-1][:8]].tolist() for v in nmf.components_]
    if ours != [t["terms"] for t in topics["topics"]]:
        sys.exit("topics differ from results/topics/topics.json")
    log(f"topics: {topics['selected_k']} on {len(civil)} civil development summaries, same as topics.json")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "config": c, "prep": prep.name, "vectorizer": vec, "model": clf,
                 "judges": judges, "search": engine, "search_vectorizer": search_vec,
                 "topic_vectorizer": topic_vec, "topic_model": nmf}, MODEL_PATH)
    log(f"saved {MODEL_PATH.relative_to(ROOT)} in {time.monotonic() - t0:.0f} s")


def load_model() -> dict:
    """Load the models saved by prepare().

    Returns: a dict with the vectoriser, the classifier, the topic model and the search
      index; exits with a message if prepare() was not run.
    Called by: main(), check() and demo_terminal.main().
    """
    import joblib

    if not MODEL_PATH.exists():
        sys.exit(f"{MODEL_PATH.relative_to(ROOT)} not found: run `python scripts/demo.py --prepare` first")
    m = joblib.load(MODEL_PATH)
    if "topic_model" not in m:
        sys.exit("demo.joblib is from an older version: run `python scripts/demo.py --prepare` again")
    return m


def vectorise(m: dict, text: str):
    """Turn a text into the classifier's input: the chosen pre-processing pipeline, then
    the fitted TF-IDF vectoriser.

    Returns: a sparse vector with one row.
    Calls: Prep.transform() (preprocess.py).
    Called by: analyse(), for a new ruling, and check(), for the test set.
    """
    from text.preprocess import PIPELINES

    if m["config"]["rep"] != "char25":
        text = PIPELINES[m["prep"]].transform([text])[0]
    return m["vectorizer"].transform([text])


def check() -> None:
    """Same confusion matrix on the test set as the paper, or exit.

    Calls: load_model(), load_corpus() and get_text() (preprocess.py) and vectorise().
    Called by: main(), for --check, to show that the demo uses the paper's model.
    """
    from sklearn.metrics import confusion_matrix

    from text.preprocess import LABELS, get_text, load_corpus

    m = load_model()
    c = m["config"]
    src = "full_text" if c["input"] == "head" else c["input"]
    test = [r for r in load_corpus() if r["split"] == "test" and r[src].strip()]
    pred = [m["model"].predict(vectorise(m, get_text(r, c["input"])))[0] for r in test]
    cm = confusion_matrix([r["label"] for r in test], pred, labels=list(LABELS)).tolist()
    paper = json.loads((RESULTS_CLASSIFICATION / "test.json").read_text(encoding="utf-8"))
    best = next(r for r in paper["results"] if r["key"] == paper["best"])
    print(f"confusion matrix (rows true, columns predicted: {', '.join(LABELS)})")
    print(f"  demo model: {cm}\n  paper:      {best['confusion_matrix']}")
    if cm != best["confusion_matrix"]:
        sys.exit("different from results/classification/test.json")
    print("same as the paper")


# --------------------------------------------------------------------------- #
# One ruling
# --------------------------------------------------------------------------- #

def from_page(page: str, url: str = "") -> dict:
    """A dgsi.pt ruling page -> record as in dataset/jtrp.json.

    Returns: the ruling as a dict, with its id and URL.
    Calls: parse_ruling() and fix_misplaced_full_text() (scrape_dgsi.py), so a new
      ruling is read exactly like the corpus.
    Called by: fetch(), main() and demo_terminal.main(), for --file.
    """
    from data.scrape_dgsi import fix_misplaced_full_text, parse_ruling

    rec = parse_ruling(page)
    if not rec.get("summary") and not rec.get("full_text"):
        sys.exit("no summary or full text found: is this a dgsi.pt ruling page?")
    fix_misplaced_full_text(rec)
    m = URL_ID_RE.search(url)
    rec["id"], rec["url"] = (m.group(1).lower() if m else ""), url
    return rec


def fetch(url: str) -> dict:
    """Download a ruling from a dgsi.pt URL and read it.

    Returns: the ruling as a dict.
    Calls: decode() (scrape_dgsi.py), from_page() and log().
    Called by: main() and demo_terminal.main(), when a URL is given.
    """
    import requests

    from data.scrape_dgsi import HEADERS, TIMEOUT, decode

    if "dgsi.pt" not in url:
        sys.exit("not a dgsi.pt address")
    if "/jtrp.nsf/" not in url:
        log("not a ruling of the Porto court: the models only know TRP rulings")
    resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
    resp.raise_for_status()
    return from_page(decode(resp.content), url)


def from_corpus(rid: str) -> dict:
    """Get a ruling of the corpus by its id.

    Returns: the ruling as a dict; exits if it is not in dataset/jtrp.json.
    Calls: rulings() (rulings.py).
    Called by: main() and demo_terminal.main(), for --id.
    """
    from text.rulings import rulings

    for r in rulings():
        if r["id"] == rid:
            return r
    sys.exit(f"{rid} is not in dataset/jtrp.json")


def known_label(rec: dict) -> tuple[str | None, str]:
    """Label of a corpus ruling, or derived from the court section of a new one.

    Returns: (label or None, where it comes from, in words).
    Calls: label_ruling() (labels.py), for a ruling that is not in the corpus.
    Called by: analyse(), to show whether the prediction is right.
    """
    from data.labels import label_ruling

    with (DATASET / "jtrp_labels.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["id"] == rec.get("id"):
                return row["label"] or None, "corpus label"
    label, how = label_ruling(rec)
    readable = {"section": "court section",
                "section+procedural_type": "court section and procedural type"}
    return label, readable.get(how, f"court section ({how.replace('_', ' ')})")


def analyse(rec: dict, m: dict, k: int) -> dict:
    """Every step of the pipeline on one ruling, as a dict for the terminal and the page.

    Returns: a dict with the cleaning counts, the predicted area and its scores and
      words, the topics, the cited provisions, dates and amounts, and the similar
      rulings.
    Calls: judge_names(), names_re(), clean_full_text() and clean_summary()
      (clean_text.py), get_text() (preprocess.py), vectorise(), top_features()
      (classify.py), known_label(), topic_contributions() (topics.py), entities()
      (entities.py) and proceedings() (split.py).
    Called by: main() and demo_terminal.main().
    """
    from classification.classify import top_features
    from data.split import proceedings
    from extraction.entities import entities
    from text.clean_text import clean_full_text, clean_summary, judge_names, names_re
    from text.preprocess import get_text
    from topics.topics import topic_contributions

    raw = {"summary": rec.get("summary") or "", "full_text": rec.get("full_text") or ""}
    res = {"id": rec.get("id", ""), "url": rec.get("url", ""), "case": rec.get("case_number", "?"),
           "date": rec.get("decision_date", "?"), "rapporteur": rec.get("judge_rapporteur", "?"),
           "summary": raw["summary"]}

    # ---- 1. cleaning -------------------------------------------------------- #
    judges_re = names_re(m["judges"] | judge_names([rec]))
    clean = {"summary": clean_summary(raw["summary"], judges_re),
             "full_text": clean_full_text(raw["full_text"], judges_re)}
    res["words"] = {p: (len(raw[p].split()), len(clean[p].split())) for p in raw}

    # ---- 2. area of law ----------------------------------------------------- #
    c, clf = m["config"], m["model"]
    res["input"] = c["input"]
    res["model"] = f"{c['rep']}, {m['prep']}, {c['model']} {json.dumps(c['params'])}"
    res["known"] = known_label(rec)
    res["pred"] = None
    text = get_text(clean, c["input"])
    if text.strip():
        x = vectorise(m, text)
        res["pred"] = clf.predict(x)[0]
        res["scores"] = dict(zip(clf.classes_, clf.decision_function(x)[0].tolist())) \
            if hasattr(clf, "decision_function") else {}
        res["terms"] = ([(t, float(w)) for t, w in TERM_RE.findall(
            top_features(clf, m["vectorizer"], x[0], res["pred"], TOP_TERMS))]
            if c["rep"] != "char25" else [])

    # ---- 3. topics (civil rulings only, as in topics.py) -------------------- #
    res["topics"] = []
    if res["pred"] == "civil" and clean["summary"].strip():
        w = topic_contributions(m["topic_model"], m["topic_vectorizer"].transform([clean["summary"]]))[0]
        if w.sum() > 0:
            res["topics"] = [(int(i), float(w[i] / w.sum())) for i in np.argsort(-w)[:TOP_TOPICS] if w[i] > 0]

    # ---- 4. citations, dates, amounts (from the raw texts, as extract.py) --- #
    res["entities"] = {p: entities(raw[p]) for p in raw}

    # ---- 5. similar earlier rulings ----------------------------------------- #
    res["similar"] = []
    if clean["summary"].strip():
        engine = m["search"]
        q = m["search_vectorizer"].transform([clean["summary"]])
        scores = np.asarray((engine.matrix @ q.T).todense()).ravel()
        date = rec.get("decision_date") or "9999-12-31"
        group = proceedings(rec.get("case_number", ""))[0]
        for j in np.argsort(-scores, kind="stable"):
            d = engine.docs[j]
            if scores[j] <= 0 or len(res["similar"]) == k:
                break
            if (d["split"] == "dev" and d["decision_date"] < date and d["group"] != group
                    and d["id"] != rec.get("id")):
                res["similar"].append({"score": float(scores[j]), "date": d["decision_date"],
                                       "label": d["label"], "url": d["url"],
                                       "case": d.get("case_number", ""), "summary": d["summary"]})
    return res


# --------------------------------------------------------------------------- #
# Reliability of each step, from the evaluation results
# --------------------------------------------------------------------------- #

def reliability() -> dict:
    """Read how reliable each step was in the paper's evaluation: test macro-F1, topic
    coherence, extraction precision and recall, and precision at 5.

    Returns: a dict, shown under each step of the demo.
    Calls: read_json().
    Called by: main() and demo_terminal.main().
    """
    out = {}
    test = read_json(RESULTS_CLASSIFICATION / "test.json")
    if test:
        best = next(r for r in test["results"] if r["key"] == test["best"])
        out["area"] = {"f1": best["macro_f1"], "ci": best["macro_f1_ci95"], "n": best["test_rulings"],
                       "per_class": {lab: v["f1"] for lab, v in best["per_class"].items()}}
    topics = read_json(RESULTS_TOPICS / "topics.json")
    if topics:
        k = topics["selected_k"]
        out["topics"] = {"k": k, "cv": topics["candidate_mean_cv"][str(k)], "n": topics["development"],
                         "list": topics["topics"]}
    ext = read_json(RESULTS_EXTRACTION / "extraction.json")
    if ext:
        out["extraction"] = {"docs": ext["documents"], **ext["article"]}
    sim = read_json(RESULTS_SIMILARITY / "precision_at_5.json")
    if sim:
        out["similarity"] = {"p5": sim["mean_precision_at_5"], "ci": sim["precision_at_5_ci95"],
                             "queries": sim["queries"]}
    return out


# --------------------------------------------------------------------------- #
# Output: terminal
# --------------------------------------------------------------------------- #

def show_text(res: dict, rel: dict) -> None:
    """Print a short plain-text summary of the analysis in the terminal.

    Called by: main(), next to the HTML page.
    """
    print(f"\n== Ruling {res['id'] or '(no id)'}\n   {res['url']}")
    print(f"   case {res['case']}, decided {res['date']}, rapporteur {res['rapporteur']}")
    print("\n-- 1. Cleaning (header, signatures, case numbers, sections, courts, judges removed)")
    for part, (a, b) in res["words"].items():
        print(f"   {part:<9} {a:>7,} -> {b:>7,} words")
    print(f"\n-- 2. Area of law ({res['input']}, {res['model']})")
    if res["pred"] is None:
        print(f"   no {res['input']}: cannot classify")
    else:
        print(f"   predicted: {res['pred'].upper()}")
        if res["scores"]:
            print("   scores:    " + "  ".join(f"{lab} {s:+.2f}" for lab, s in res["scores"].items()))
        if res["terms"]:
            print("   because of: " + " ".join(f"{t}({w:.2f})" for t, w in res["terms"]))
    label, how = res["known"]
    if label and res["pred"]:
        print(f"   known:     {label.upper()} (from {how}) -> {'correct' if label == res['pred'] else 'WRONG'}")
    print("\n-- 3. Topics (civil rulings only)")
    names = [t["name"] for t in rel.get("topics", {}).get("list", [])]
    for i, share in res["topics"]:
        print(f"   {100 * share:5.1f} %  {names[i] if i < len(names) else i}")
    if not res["topics"]:
        print("   - (not a civil ruling, or no topic term in the summary)")
    print("\n-- 4. Cited provisions, dates and amounts")
    for part, e in res["entities"].items():
        cits = e["citations"]
        more = f" ... (+{len(cits) - MAX_CITATIONS})" if len(cits) > MAX_CITATIONS else ""
        print(f"   {part}: {len(cits)} provisions: {', '.join(cits[:MAX_CITATIONS]) or '-'}{more}")
        print(f"   {'':{len(part)}}  dates: {', '.join(e['dates']) or '-'}")
        print(f"   {'':{len(part)}}  amounts (EUR): {', '.join(e['amounts_eur']) or '-'}")
    print("\n-- 5. Similar earlier rulings (summaries, TF-IDF + cosine)")
    for i, s in enumerate(res["similar"], 1):
        print(f"   {i}. {s['score']:.3f}  {s['date']}  {s['label']:<8} {s['url']}")
        print(f"      {' '.join(s['summary'].split())[:160]} ...")
    if not res["similar"]:
        print("   - (no summary, or no earlier ruling shares a word with it)")


# --------------------------------------------------------------------------- #
# Output: page
# --------------------------------------------------------------------------- #

CSS = """
:root { --ink:#1d2530; --muted:#5b6675; --line:#dfe3e8; --bg:#f5f6f8; --card:#fff;
        --accent:#7a1f1f; --civil:#2f6db5; --criminal:#b5452f; --labour:#2f8a5b;
        --ok:#2f8a5b; --bad:#c0392b; }
* { box-sizing:border-box; }
body { margin:0; font:18px/1.5 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
       color:var(--ink); background:var(--bg); }
header { background:var(--accent); color:#fff; padding:22px 40px; }
header h1 { margin:0; font-size:26px; font-weight:600; }
header p { margin:4px 0 0; opacity:.85; font-size:16px; }
main { max-width:1150px; margin:0 auto; padding:24px 40px 60px; }
.steps { display:flex; gap:8px; margin:0 0 22px; flex-wrap:wrap; }
.steps a { flex:1; text-align:center; padding:8px 10px; background:var(--card); border:1px solid var(--line);
           border-radius:8px; color:var(--muted); text-decoration:none; font-size:15px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:22px 26px;
        margin:0 0 18px; }
.card h2 { margin:0 0 14px; font-size:21px; }
.card h2 span { display:inline-block; width:30px; height:30px; line-height:30px; text-align:center;
                border-radius:50%; background:var(--accent); color:#fff; font-size:16px; margin-right:10px; }
.meta { display:grid; grid-template-columns:repeat(4, auto); gap:6px 28px; font-size:16px; }
.meta b { display:block; color:var(--muted); font-weight:500; font-size:13px; text-transform:uppercase; }
.reliab { margin:16px 0 0; padding:10px 14px; background:var(--bg); border-radius:8px; font-size:15px;
          color:var(--muted); }
.reliab b { color:var(--ink); }
.badge { display:inline-block; padding:4px 14px; border-radius:20px; color:#fff; font-weight:700;
         font-size:22px; letter-spacing:.5px; }
.small { display:inline-block; padding:1px 9px; border-radius:12px; color:#fff; font-size:13px; }
.civil { background:var(--civil); } .criminal { background:var(--criminal); } .labour { background:var(--labour); }
.verdict { margin-left:14px; font-weight:700; }
.verdict.ok { color:var(--ok); } .verdict.bad { color:var(--bad); }
.row { display:grid; grid-template-columns:110px 1fr 70px; align-items:center; gap:12px; margin:6px 0; }
.track { position:relative; height:16px; background:var(--bg); border-radius:8px; }
.track .mid { position:absolute; left:50%; top:-3px; bottom:-3px; border-left:2px solid var(--line); }
.bar { position:absolute; top:0; height:16px; border-radius:8px; }
.num { text-align:right; font-variant-numeric:tabular-nums; }
.chips { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0; }
.chip { padding:3px 10px; border-radius:14px; background:#eef1f5; border:1px solid var(--line);
        font-size:15px; font-family:"SF Mono", Menlo, Consolas, monospace; }
.chip i { color:var(--muted); font-style:normal; font-size:12px; margin-left:4px; }
.label { color:var(--muted); font-size:14px; margin:14px 0 2px; text-transform:uppercase; }
.topic { margin:10px 0 14px; }
.topic .head { display:grid; grid-template-columns:1fr 70px; gap:12px; align-items:center; }
.topic p { margin:4px 0; color:var(--muted); font-size:15px; }
table { width:100%; border-collapse:collapse; }
td { padding:10px 8px; border-top:1px solid var(--line); vertical-align:top; font-size:15px; }
td.rank { font-weight:700; width:30px; }
td.score { width:150px; }
td.score .track { height:10px; margin-top:6px; } td.score .bar { height:10px; background:var(--accent); }
a { color:var(--civil); }
details summary { cursor:pointer; color:var(--muted); font-size:15px; }
.text { white-space:pre-wrap; font-size:15px; background:var(--bg); padding:12px 16px; border-radius:8px;
        margin-top:8px; }
.warn { color:var(--bad); font-weight:600; }
.small-muted { color:var(--muted); font-size:15px; }
"""


def esc(s) -> str:
    """Returns: the text escaped for HTML.
    Called by: badge(), chips() and write_page().
    """
    return html.escape(str(s))


def pct(v: float) -> str:
    """Returns: a share as a percentage with one decimal, e.g. '41.4 %'.
    Called by: write_page(), for the topic shares.
    """
    return f"{100 * v:.1f} %"


def badge(label: str | None, cls: str = "small") -> str:
    """Returns: the HTML of a coloured label for an area of law ('–' if there is none).
    Calls: esc().
    Called by: score_rows() and write_page().
    """
    return f'<span class="{cls} {esc(label)}">{esc(label)}</span>' if label else "–"


def score_rows(scores: dict) -> str:
    """Bars centred on 0 for the decision scores of the linear model.

    Returns: the HTML of one bar per area.
    Calls: badge().
    Called by: write_page(), for the area-of-law section.
    """
    top = max((abs(v) for v in scores.values()), default=1) or 1
    out = []
    for lab, v in scores.items():
        width = 50 * abs(v) / top
        left = 50 if v >= 0 else 50 - width
        colour = f"var(--{lab})" if v >= 0 else "#c8ced6"
        out.append(f'<div class="row"><div>{badge(lab)}</div><div class="track"><div class="mid"></div>'
                   f'<div class="bar" style="left:{left:.1f}%;width:{width:.1f}%;background:{colour}"></div>'
                   f'</div><div class="num">{v:+.2f}</div></div>')
    return "".join(out)


def chips(items, weights: bool = False) -> str:
    """Returns: the HTML of a list of small boxes (terms, citations), with their weights if
      weights is True.
    Calls: esc().
    Called by: write_page().
    """
    if not items:
        return '<p class="small-muted">–</p>'
    if weights:
        return '<div class="chips">' + "".join(
            f'<span class="chip">{esc(t)}<i>{w:.2f}</i></span>' for t, w in items) + "</div>"
    return '<div class="chips">' + "".join(f'<span class="chip">{esc(t)}</span>' for t in items) + "</div>"


def write_page(res: dict, rel: dict, path: Path) -> None:
    """Write the analysis as an HTML page with the five steps (cleaning, area of law,
    topics, citations, similar rulings), each with its evaluation result.

    Calls: esc(), pct(), badge(), score_rows() and chips().
    Called by: main().
    """
    label, how = res["known"]
    pred = res["pred"]

    # ---- header and ruling --------------------------------------------------- #
    parts = [f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Ruling {esc(res['case'])}</title><style>{CSS}</style></head><body>
<header><h1>Ruling analysis · Tribunal da Relação do Porto</h1>
<p>Text mining pipeline for the law firm: area of law, topics, cited provisions and similar earlier rulings</p></header>
<main>
<nav class="steps"><a href="#s1">1 Cleaning</a><a href="#s2">2 Area of law</a><a href="#s3">3 Topics</a>
<a href="#s4">4 Citations</a><a href="#s5">5 Similar rulings</a></nav>
<section class="card"><div class="meta">
<div><b>Case</b>{esc(res['case'])}</div><div><b>Decided</b>{esc(res['date'])}</div>
<div><b>Rapporteur</b>{esc(res['rapporteur'])}</div>
<div><b>Source</b>{f'<a href="{esc(res["url"])}" target="_blank">dgsi.pt ↗</a>' if res['url'] else '–'}</div>
</div>
<details><summary>Summary (sumário) as published</summary><div class="text">{esc(res['summary']) or '–'}</div></details>
</section>"""]

    # ---- 1. cleaning --------------------------------------------------------- #
    rows = "".join(f"<tr><td>{p.replace('_', ' ')}</td><td class='num'>{a:,}</td><td class='num'>{b:,}</td>"
                   f"<td class='num'>{(a - b):,}</td></tr>" for p, (a, b) in res["words"].items())
    parts.append(f"""<section class="card" id="s1"><h2><span>1</span>Cleaning</h2>
<table><tr><td></td><td class="num"><b>words before</b></td><td class="num"><b>after</b></td>
<td class="num"><b>removed</b></td></tr>{rows}</table>
<div class="reliab">Removed before any model sees the text: header and signatures, case numbers, court sections,
court names that contain the area (e.g. <i>Juízo Criminal</i>) and judges' names. They would reveal the
label without reading the case.</div></section>""")

    # ---- 2. area of law ------------------------------------------------------ #
    if pred is None:
        body = f"<p class='warn'>No {esc(res['input'].replace('_', ' '))}: cannot classify.</p>"
    else:
        verdict = ""
        if label:
            ok = label == pred
            verdict = (f'<span class="verdict {"ok" if ok else "bad"}">{"✓ correct" if ok else "✗ wrong"}'
                       f'</span> <span class="small-muted">known: {badge(label)} from {esc(how)}</span>')
        ranked = sorted(res["scores"].values(), reverse=True)
        margin = ranked[0] - ranked[1] if len(ranked) > 1 else None
        body = (f'<p><span class="badge {esc(pred)}">{esc(pred).upper()}</span>{verdict}</p>'
                + score_rows(res["scores"])
                + (f'<p class="small-muted">Margin to the second area: <b>{margin:.2f}</b></p>'
                   if margin is not None else "")
                + '<div class="label">Words in this ruling that pushed towards '
                + f'{esc(pred)}</div>' + chips(res["terms"], weights=True))
    a = rel.get("area")
    note = (f"Linear model on the {esc(res['input'].replace('_', ' '))} ({esc(res['model'])}). "
            + (f"On {a['n']:,} unseen 2026 test rulings: <b>macro-F1 {a['f1']:.3f}</b> "
               f"(95% CI {a['ci'][0]:.3f}–{a['ci'][1]:.3f}); F1 per area: "
               + ", ".join(f"{k} {v:.3f}" for k, v in a["per_class"].items()) if a else ""))
    parts.append(f'<section class="card" id="s2"><h2><span>2</span>Area of law</h2>{body}'
                 f'<div class="reliab">{note}</div></section>')

    # ---- 3. topics ----------------------------------------------------------- #
    t = rel.get("topics", {})
    names = t.get("list", [])
    if res["topics"]:
        body = ""
        for i, share in res["topics"]:
            info = names[i] if i < len(names) else {"name": f"topic {i}", "terms": [], "interpretation": "",
                                                    "examples": []}
            ex = " · ".join(f'<a href="{esc(e["url"])}" target="_blank">{esc(e["case_number"])}</a>'
                            for e in info.get("examples", [])[:2])
            body += (f'<div class="topic"><div class="head"><div><b>{esc(info["name"])}</b>'
                     f'<div class="track" style="margin-top:6px"><div class="bar civil" '
                     f'style="left:0;width:{100 * share:.1f}%"></div></div></div>'
                     f'<div class="num">{pct(share)}</div></div>'
                     f'<p>{esc(info["interpretation"])}</p>{chips(info["terms"])}'
                     + (f'<p>Typical rulings: {ex}</p>' if ex else "") + "</div>")
    elif pred and pred != "civil":
        body = "<p class='small-muted'>Topics were modelled for civil rulings only (71.7% of the labelled rulings).</p>"
    else:
        body = "<p class='small-muted'>No topic: the summary shares no term with the topic model.</p>"
    note = (f"NMF with {t['k']} topics on {t['n']:,} civil development summaries; mean coherence "
            f"c<sub>v</sub> {t['cv']:.3f}. Shares are of this ruling's topic weight." if t else "")
    parts.append(f'<section class="card" id="s3"><h2><span>3</span>Topics</h2>{body}'
                 f'<div class="reliab">{note}</div></section>')

    # ---- 4. citations, dates, amounts ---------------------------------------- #
    body = ""
    for part, e in res["entities"].items():
        body += (f'<div class="label">{part.replace("_", " ")}: {len(e["citations"])} cited provisions</div>'
                 + chips(e["citations"])
                 + f'<p class="small-muted">Dates: {esc(", ".join(e["dates"])) or "–"}<br>'
                 f'Amounts (EUR): {esc(", ".join(e["amounts_eur"])) or "–"}</p>')
    x = rel.get("extraction")
    note = (f"Rules and a dictionary of codes, on the raw text. Cited articles on {x['docs']} manually "
            f"annotated test rulings: <b>precision {x['precision']:.3f}</b> "
            f"(95% CI {x['precision_ci95'][0]:.3f}–{x['precision_ci95'][1]:.3f}), "
            f"<b>recall {x['recall']:.3f}</b> ({x['recall_ci95'][0]:.3f}–{x['recall_ci95'][1]:.3f}). "
            "Dates and amounts were not evaluated." if x else "")
    parts.append(f'<section class="card" id="s4"><h2><span>4</span>Cited provisions, dates and amounts</h2>'
                 f'{body}<div class="reliab">{note}</div></section>')

    # ---- 5. similar rulings -------------------------------------------------- #
    if res["similar"]:
        rows = "".join(
            f'<tr><td class="rank">{i}</td><td class="score">{s["score"]:.3f}<div class="track">'
            f'<div class="bar" style="left:0;width:{100 * s["score"]:.1f}%"></div></div></td>'
            f'<td>{esc(s["date"])}<br>{badge(s["label"])}</td>'
            f'<td>{esc(" ".join(s["summary"].split())[:300])} …<br>'
            f'<a href="{esc(s["url"])}" target="_blank">{esc(s["case"]) or "dgsi.pt"} ↗</a></td></tr>'
            for i, s in enumerate(res["similar"], 1))
        body = f"<table>{rows}</table>"
    else:
        body = "<p class='warn'>No summary, or no earlier ruling shares a word with it.</p>"
    s = rel.get("similarity")
    note = ("Cosine similarity of TF-IDF summaries (words and word pairs); only earlier development "
            "rulings of other proceedings. "
            + (f"Judged by the group on {s['queries']} test queries: <b>precision@5 {s['p5']:.2f}</b> "
               f"(95% CI {s['ci'][0]:.2f}–{s['ci'][1]:.2f})." if s else "Relevance judging not yet scored."))
    parts.append(f'<section class="card" id="s5"><h2><span>5</span>Similar earlier rulings</h2>{body}'
                 f'<div class="reliab">{note}</div></section>')

    parts.append(f"<p class='small-muted'>Generated {datetime.now():%Y-%m-%d %H:%M} by scripts/demo.py.</p>"
                 "</main></body></html>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


# --------------------------------------------------------------------------- #

def main() -> None:
    """Command line of the browser demo: prepare or check the models, or analyse a ruling
    (URL, saved page or corpus id), print a summary and open the page.

    Calls: prepare(), check(), fetch(), from_page() with decode() (scrape_dgsi.py),
      from_corpus(), load_model(), analyse(), reliability(), show_text() and
      write_page().
    Called by: the command line (python scripts/demo.py ...).
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("url", nargs="?", help="dgsi.pt address of a ruling")
    what.add_argument("--file", type=Path, help="a saved dgsi.pt ruling page")
    what.add_argument("--id", help="a ruling of the corpus")
    what.add_argument("--prepare", action="store_true", help="fit the models and build the search index")
    what.add_argument("--check", action="store_true", help="compare the model with the paper on the test set")
    ap.add_argument("-k", type=int, default=5, help="similar rulings to show (default: 5)")
    ap.add_argument("--no-open", action="store_true", help="write the page without opening the browser")
    args = ap.parse_args()

    if args.prepare:
        prepare()
        return
    if args.check:
        check()
        return
    m = load_model()
    if args.url:
        rec = fetch(args.url)
    elif args.file:
        from data.scrape_dgsi import decode
        rec = from_page(decode(args.file.read_bytes()))
    else:
        rec = from_corpus(args.id)
    res, rel = analyse(rec, m, args.k), reliability()
    show_text(res, rel)
    path = PAGE_DIR / f"{res['id'] or 'ruling'}.html"
    write_page(res, rel, path)
    print(f"\npage: {path.relative_to(ROOT)}")
    if not args.no_open:
        webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
