#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import EMB_DIR, FIG_DIR, GEN_DIR, MODELS_DIR, RAW, RESULTS_CLASSIFICATION
from text.preprocess import (HEAD_WORDS, LABEL_NAMES, LABELS, PIPELINES,
                             STEPS, Prep, get_text, load_corpus, log)

OUT = RESULTS_CLASSIFICATION

INPUTS = ["summary", "head", "full_text"]
INPUT_NAMES = {"summary": "Summary", "head": f"Full text, first {HEAD_WORDS:,} words",
               "full_text": "Full text"}

REPS = {"summary": ["word1", "word12", "char25"], "head": ["word1", "word12"],
        "full_text": ["word1"]}
REP_NAMES = {"word1": "TF-IDF words", "word12": "TF-IDF words + bigrams",
             "char25": "TF-IDF char. 2--5-grams", "emb": "Sentence embeddings"}
# class_weight="balanced": the classes are imbalanced and the target is macro-F1.
GRID = {
    "complement_nb": [{"alpha": a} for a in (0.1, 0.3, 1.0)],
    "logreg": [{"C": c} for c in (1.0, 10.0, 100.0)],
    "linear_svm": [{"C": c} for c in (0.1, 1.0, 10.0)],
}
EMB_GRID = {"logreg": [{"C": c} for c in (0.1, 1.0, 10.0)]}
MODEL_NAMES = {"majority": "Majority class", "complement_nb": "Complement NB",
               "logreg": "Logistic regression", "linear_svm": "Linear SVM"}
# Shorter names for the main results table, which has many columns.
SHORT_MODEL = {"majority": "Majority class", "complement_nb": "Compl. NB",
               "logreg": "Log. reg.", "linear_svm": "Linear SVM"}
SHORT_INPUT = {"summary": "Summary", "head": f"First {HEAD_WORDS:,} words", "full_text": "Full text"}
# Fixed models used to compare pre-processing pipelines (stage A).
PREP_MODELS = [("logreg", {"C": 10.0}), ("linear_svm", {"C": 1.0})]


def make_model(name: str, params: dict, seed: int):
    """Create an untrained classifier: majority class, Complement Naive Bayes, logistic
    regression or linear SVM (the last two with balanced class weights).

    Returns: a scikit-learn estimator.
    Called by: cv_eval() and cmd_cv(), for every configuration, cmd_test(), to refit the
      chosen ones, and demo.prepare(), to fit the paper's model for the demo.
    """
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "complement_nb":
        return ComplementNB(**params)
    if name == "logreg":
        return LogisticRegression(max_iter=3000, class_weight="balanced", **params)
    if name == "linear_svm":
        return LinearSVC(class_weight="balanced", random_state=seed, **params)
    raise ValueError(name)


def make_vectorizer(rep: str, min_df: int, max_features: int):
    """Create an untrained TF-IDF vectoriser: words, words and bigrams, or character
    2-5-grams.

    Returns: a TfidfVectorizer with the paper's settings (sublinear tf, min_df, max_df
      0.95, max_features).
    Called by: cv_eval(), cmd_cv(), cmd_test() and demo.prepare().
    """
    common = dict(min_df=min_df, max_df=0.95, sublinear_tf=True,
                  max_features=max_features, dtype=np.float32)
    if rep == "char25":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, **common)
    return TfidfVectorizer(token_pattern=r"\S+", lowercase=False,
                           ngram_range=(1, 2) if rep == "word12" else (1, 1), **common)


def key_of(c: dict) -> str:
    """'summary|word1|tokens+lower+stop+legal+stem|logreg|{"C": 10.0}'.

    Returns: a string that identifies one configuration (input, representation,
      pipeline, model, hyperparameters).
    Called by: cmd_cv(), to store the results, and cmd_test(), to find the
      configurations fixed before the test.
    """
    return "|".join([c["input"], c["rep"], c["prep"], c["model"],
                     json.dumps(c["params"], sort_keys=True)])


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def scores_from_cm(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-class precision, recall, F1 from a confusion matrix (rows = true).

    Returns: three arrays (precision, recall, F1), one value per class.
    Called by: macro_f1(), bootstrap_f1() and cmd_test().
    """
    tp = np.diag(cm).astype(float)
    pred, true = cm.sum(axis=0), cm.sum(axis=1)
    p = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    r = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
    return p, r, f


def codes(y) -> np.ndarray:
    """Turn labels into class numbers, in the order of LABELS.

    Returns: a numpy array of integers.
    Called by: cmd_test(), so the bootstrap can build confusion matrices with
      np.bincount.
    """
    idx = {lab: i for i, lab in enumerate(LABELS)}
    return np.array([idx[v] for v in y])


def macro_f1(y, pred) -> float:
    """Returns: the macro-F1 (mean of the per-class F1) of a set of predictions.
    Calls: scores_from_cm().
    Called by: cv_eval(), for each fold.
    """
    cm = confusion_matrix(y, pred, labels=list(LABELS))
    return float(scores_from_cm(cm)[2].mean())


def bootstrap_f1(yc: np.ndarray, pc: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Macro-F1 and per-class F1 for each resample (rows of idx): shape (n, 1 + classes).

    Calls: scores_from_cm(), for each resample.
    Called by: cmd_test(), for the 95% intervals and the paired differences between
      configurations.
    """
    k = len(LABELS)
    out = np.empty((len(idx), k + 1))
    for b, i in enumerate(idx):
        cm = np.bincount(yc[i] * k + pc[i], minlength=k * k).reshape(k, k)
        f = scores_from_cm(cm)[2]
        out[b, 0], out[b, 1:] = f.mean(), f
    return out


def ci(v: np.ndarray) -> list[float]:
    """Returns: the 2.5th and 97.5th percentiles of bootstrap values (the 95% interval).
    Called by: cmd_test().
    """
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


# --------------------------------------------------------------------------- #
# System information and cost
# --------------------------------------------------------------------------- #

def peak_memory_mb() -> float | None:
    """Peak memory of this process so far, on Linux, macOS or Windows.

    Returns: megabytes, or None if it cannot be measured.
    Called by: cmd_cv() and cmd_test(), for the computational cost.
    """
    try:
        import resource
    except ImportError:                                
        try:
            import psutil
            return round(psutil.Process().memory_info().peak_wset / 2 ** 20, 1)
        except Exception:
            return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (2 ** 20 if sys.platform == "darwin" else 2 ** 10), 1)


def hardware() -> dict:
    """Describe the computer: platform, processor, cores, RAM and versions of Python and
    scikit-learn.

    Returns: a dict, saved with the results so the times can be interpreted.
    Called by: cmd_cv() and cmd_test().
    """
    info = {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
            "cpus": os.cpu_count(), "python": platform.python_version()}
    try:
        info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1)
    except (ValueError, OSError, AttributeError):
        pass
    try:
        import sklearn
        info["scikit_learn"] = sklearn.__version__
    except ImportError:
        pass
    return info


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

class Data:
    """Development and test rulings, folds, and cached pre-processed texts."""

    def __init__(self, folds: int, seed: int):
        """Load the cleaned labelled rulings, split them into development and test, and
        assign each development ruling to a cross-validation fold (stratified by label,
        each proceedings in one fold).

        Calls: load_corpus() (preprocess.py).
        Called by: cmd_cv() and cmd_test(), which create one Data object per run.
        """
        self.recs = load_corpus()
        self.dev = [r for r in self.recs if r["split"] == "dev"]
        self.test = [r for r in self.recs if r["split"] == "test"]
        y = np.array([r["label"] for r in self.dev])
        groups = np.array([r["group"] for r in self.dev])
        sgkf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        self.fold = {}
        for k, (_, va) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
            for i in va:
                self.fold[self.dev[i]["id"]] = k
        self.n_folds = folds
        self._docs: dict = {}

    def rows(self, split: str, field: str) -> list[dict]:
        """Rulings of a split that have a non-empty text for this input.

        Returns: the list of rulings.
        Called by: cv_eval(), cmd_cv() (ablation) and cmd_test().
        """
        src = field if field != "head" else "full_text"
        return [r for r in (self.dev if split == "dev" else self.test) if r[src].strip()]

    def texts(self, rows: list[dict], field: str, rep: str, prep: Prep) -> list[str]:
        """Inputs for the vectoriser: pre-processed words, or the cleaned text for char n-grams.

        Keeps the last few pre-processed inputs in memory, since the same input is used
        by several models.
        Returns: one string per ruling.
        Calls: get_text(), Prep.prepare() and Prep.transform() (preprocess.py), and
          log().
        Called by: cv_eval(), cmd_cv() and cmd_test().
        """
        raw = [get_text(r, field) for r in rows]
        if rep == "char25":
            return raw
        key = (field, prep.name, tuple(r["id"] for r in rows))
        if key not in self._docs:
            t0 = time.monotonic()
            prep.prepare(raw)
            self._docs[key] = prep.transform(raw)
            log(f"  pre-processed {len(rows)} texts ({field}, {prep.name}) "
                f"in {time.monotonic() - t0:.0f} s")
            if len(self._docs) > 4:
                self._docs.pop(next(iter(self._docs)))
        return self._docs[key]


def _chunks_by_tokens(texts: list[str], tokenizer, size: int, max_chunks: int) -> list[list[str]]:
    """Cut each text into pieces of at most `size` sub-word tokens of the
    encoder's own tokenizer (the first `max_chunks` pieces), cutting between
    tokens and keeping the original characters.

    Returns: for each text, its list of pieces.
    Called by: embed(), so no part of a piece is silently dropped by the encoder.
    """
    out = []
    for i in range(0, len(texts), 256):
        batch = [t if t.strip() else "." for t in texts[i:i + 256]]
        enc = tokenizer(batch, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False, verbose=False)
        for text, offsets in zip(batch, enc["offset_mapping"]):
            pieces = []
            for a in range(0, max(1, len(offsets)), size):
                win = offsets[a:a + size]
                if not win:
                    break
                pieces.append(text[win[0][0]:win[-1][1]])
                if len(pieces) == max_chunks:
                    break
            out.append(pieces or [text])
    return out


def embed(rows: list[dict], field: str, model_name: str,
          max_chunks: int) -> tuple[np.ndarray, float] | None:
    """Sentence embeddings, one per ruling, cached in dataset/raw/embeddings/.

    Returns (vectors in the order of `rows`, encoding seconds per ruling), or
    None if sentence-transformers is not installed.

    An encoder reads at most `max_seq_length` sub-word tokens (128 for
    paraphrase-multilingual-mpnet-base-v2) and silently drops the rest. So
    each text is cut, with the encoder's own tokenizer, into pieces that fit
    (the first `max_chunks` pieces); each piece is encoded and the ruling's
    vector is the mean of its pieces, re-normalised. The encoder is not
    trained on our labels, so encoding all rulings at once does not leak
    anything into the cross-validation.

    Calls: _chunks_by_tokens(), get_text() and log().
    Called by: cv_eval(), for the embedding rows of the cross-validation, and
      cmd_test().
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        log("sentence-transformers not installed: no embeddings "
            "(pip install sentence-transformers)")
        return None
    model = SentenceTransformer(model_name)
    max_tokens = int(getattr(model, "max_seq_length", 128) or 128)
    size = max_tokens - 4              
    safe = model_name.replace("/", "__")
    path = EMB_DIR / f"{safe}__{field}__tok{max_tokens}x{max_chunks}.npz"
    ids = [r["id"] for r in rows]
    cached, cached_seconds = {}, 0.0
    if path.exists():
        z = np.load(path, allow_pickle=False)
        cached = dict(zip(z["ids"].tolist(), z["X"]))
        cached_seconds = float(z["seconds"])
        if all(i in cached for i in ids):
            return np.stack([cached[i] for i in ids]), cached_seconds / max(1, len(cached))
    todo = [r for r in rows if r["id"] not in cached]
    texts = [get_text(r, field) for r in todo]
    chunked = _chunks_by_tokens(texts, model.tokenizer, size, max_chunks)
    pieces = [c for cs in chunked for c in cs]
    owner = np.array([j for j, cs in enumerate(chunked) for _ in cs])
    sample = pieces[:: max(1, len(pieces) // 500)]
    lens = [len(x) for x in model.tokenizer(sample, add_special_tokens=True,
                                            truncation=False, verbose=False)["input_ids"]]
    cut = float(np.mean([n > max_tokens for n in lens])) if lens else 0.0
    log(f"  encoding {len(todo)} texts ({field}) with {model_name}: {len(pieces)} pieces of "
        f"<= {max_tokens} tokens ({cut:.1%} still too long) ...")
    t0 = time.monotonic()
    E = model.encode(pieces, batch_size=32, show_progress_bar=True,
                     normalize_embeddings=True, convert_to_numpy=True)
    seconds = time.monotonic() - t0
    X = np.zeros((len(todo), E.shape[1]), dtype=np.float32)
    np.add.at(X, owner, E)
    X /= np.maximum(1e-12, np.linalg.norm(X, axis=1, keepdims=True))
    cached.update(zip((r["id"] for r in todo), X))
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    all_ids = sorted(cached)
    np.savez(path, ids=np.array(all_ids), X=np.stack([cached[i] for i in all_ids]),
             seconds=cached_seconds + seconds)
    log(f"  encoded {len(pieces)} pieces in {seconds:.0f} s")
    return np.stack([cached[i] for i in ids]), seconds / max(1, len(todo))


# --------------------------------------------------------------------------- #
# Cross-validation
# --------------------------------------------------------------------------- #

def cv_eval(data: Data, args, field: str, rep: str, prep: Prep,
            models: list[tuple[str, dict]]) -> list[dict]:
    """CV macro-F1 of each model on one (input, representation, pipeline).

    The representation is fitted inside each fold on the training part only.
    Returns one row per model with per-fold scores and out-of-fold predictions.

    Calls: Data.rows(), Data.texts() or embed(), make_vectorizer(), make_model(),
      macro_f1() and log().
    Called by: cmd_cv(), for the pre-processing comparison, the grid of inputs,
      representations and models, and the ablation.
    """
    rows = data.rows("dev", field)
    y = np.array([r["label"] for r in rows])
    folds = np.array([data.fold[r["id"]] for r in rows])
    if rep == "emb":
        got = embed(rows, field, args.embeddings, args.max_chunks)
        if got is None:
            return []
        dense = got[0]
    else:
        docs = data.texts(rows, field, rep, prep)
    res = {i: {"f1": [], "acc": [], "fit_s": [], "oof": np.empty(len(y), dtype=object)}
           for i in range(len(models))}
    t0 = time.monotonic()
    for k in range(data.n_folds):
        tr, va = folds != k, folds == k
        if rep == "emb":
            Xtr, Xva = dense[tr], dense[va]
        else:
            vec = make_vectorizer(rep, args.min_df, args.max_features)
            Xtr = vec.fit_transform([d for d, m in zip(docs, tr) if m])
            Xva = vec.transform([d for d, m in zip(docs, va) if m])
        for i, (name, params) in enumerate(models):
            t1 = time.monotonic()
            clf = make_model(name, params, args.seed).fit(Xtr, y[tr])
            res[i]["fit_s"].append(time.monotonic() - t1)
            pred = clf.predict(Xva)
            res[i]["f1"].append(macro_f1(y[va], pred))
            res[i]["acc"].append(float((pred == y[va]).mean()))
            res[i]["oof"][va] = pred
    out = []
    for i, (name, params) in enumerate(models):
        r = res[i]
        out.append({"input": field, "rep": rep, "prep": prep.name if rep in ("word1", "word12") else "-",
                    "model": name, "params": params,
                    "cv_macro_f1": round(float(np.mean(r["f1"])), 4),
                    "cv_macro_f1_std": round(float(np.std(r["f1"])), 4),
                    "cv_accuracy": round(float(np.mean(r["acc"])), 4),
                    "fold_f1": [round(v, 4) for v in r["f1"]],
                    "fit_seconds_per_fold": round(float(np.mean(r["fit_s"])), 2),
                    "_oof": dict(zip((x["id"] for x in rows), r["oof"]))})
    best = max(out, key=lambda r: r["cv_macro_f1"])
    log(f"  {field:<9} {rep:<6} {prep.name if rep in ('word1', 'word12') else '':<30} "
        f"best {best['model']} {best['params']} macro-F1 {best['cv_macro_f1']:.4f} "
        f"({time.monotonic() - t0:.0f} s)")
    return out


def all_models(rep: str) -> list[tuple[str, dict]]:
    """List the classifiers and hyperparameters to try: the majority baseline plus the grid
    (GRID for TF-IDF, EMB_GRID for embeddings).

    Returns: a list of (model name, parameters).
    Called by: cmd_cv().
    """
    grid = EMB_GRID if rep == "emb" else GRID
    return [("majority", {})] + [(n, p) for n, ps in grid.items() for p in ps]


def strip(row: dict) -> dict:
    """Returns: a copy of a result row without its private fields (those starting with '_',
      such as out-of-fold predictions).
    Called by: cmd_cv(), before saving cv.json.
    """
    return {k: v for k, v in row.items() if not k.startswith("_")}


def cmd_cv(args) -> None:
    """Cross-validation on the development set only: choose the pre-processing pipeline,
    then the input, representation, classifier and hyperparameters, then run the
    ablation; write results/classification/ (cv.json and CSVs) and the tables of
    Sections 4 and 6.

    Calls: Data, cv_eval(), all_models(), key_of(), strip(), the nested best_where(),
      make_vectorizer() and make_model() (term weights of the best model),
      write_tab_preprocessing(), write_tab_ablation(), hardware(), peak_memory_mb() and
      log().
    Called by: main(), for `classify.py cv`.
    """
    t_start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    data = Data(args.folds, args.seed)
    log(f"{len(data.dev)} development rulings ({dict(Counter(r['label'] for r in data.dev))}), "
        f"{args.folds} folds; the test set is not read")
    with (OUT / "folds.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "fold"])
        w.writerows(sorted(data.fold.items()))

    # ---- A. pre-processing pipelines (summaries) ------------------------- #
    log("A. pre-processing pipelines, summaries, TF-IDF words")
    prep_rows = []
    for p in STEPS:
        try:
            prep_rows += cv_eval(data, args, "summary", "word1", p, PREP_MODELS)
        except SystemExit as e:                          # spaCy missing: skip lemmas
            if p.norm != "lemma":
                raise
            log(f"  {p.name}: skipped ({str(e).splitlines()[0]})")
    by_prep: dict[str, list[float]] = defaultdict(list)
    for r in prep_rows:
        by_prep[r["prep"]].append(r["cv_macro_f1"])
    order = [p.name for p in STEPS]
    chosen_name = max(by_prep, key=lambda n: (round(float(np.mean(by_prep[n])), 3), -order.index(n)))
    prep = PIPELINES[chosen_name]
    log(f"chosen pre-processing: {chosen_name}")

    # ---- B. inputs x representations x classifiers ----------------------- #
    log("B. inputs, representations and classifiers")
    grid_rows = []
    for field in args.inputs:
        for rep in REPS[field]:
            grid_rows += cv_eval(data, args, field, rep, prep, all_models(rep))
        if args.embeddings and (field != "full_text" or args.embed_full_text):
            grid_rows += cv_eval(data, args, field, "emb", prep, all_models("emb"))
    learned = [r for r in grid_rows if r["model"] != "majority"]
    best = max(learned, key=lambda r: r["cv_macro_f1"])
    log(f"best configuration: {best['input']} / {best['rep']} / {best['model']} "
        f"{best['params']}: CV macro-F1 {best['cv_macro_f1']:.4f}")

    def best_where(**cond) -> dict | None:
        """Returns: the result row with the highest CV macro-F1 among those matching the
          given fields, or None.
        Called by: cmd_cv(), to pick the best configuration of each input, classifier
          and representation.
        """
        cands = [r for r in learned if all(r[k] == v for k, v in cond.items())]
        return max(cands, key=lambda r: r["cv_macro_f1"]) if cands else None

    # ---- C. ablation: one component changed at a time --------------------- #
    log("C. ablation of the best configuration")
    ablation = [{"component": "best", "variant": "best configuration", **strip(best)}]
    if best["rep"] in ("word1", "word12"):
        variants = []
        for attr, what in (("lower", "lower case"), ("stop", "stopwords (NLTK)"),
                           ("legal", "legal stopwords")):
            on = getattr(prep, attr)
            variants.append((f"{'without' if on else 'with'} {what}",
                             replace(prep, **{attr: not on})))
        norm_names = {"": "no stemming or lemmas", "stem": "stemming (RSLP)",
                      "lemma": "lemmas (spaCy)"}
        for norm in ("", "stem", "lemma"):
            if norm != prep.norm:
                variants.append((f"with {norm_names[norm]}" if norm else norm_names[norm],
                                 replace(prep, norm=norm)))
        for label, p in variants:
            try:
                rows = cv_eval(data, args, best["input"], best["rep"], p,
                               [(best["model"], best["params"])])
            except SystemExit as e:
                log(f"  {label}: skipped ({str(e).splitlines()[0]})")
                continue
            ablation += [{"component": "pre-processing", "variant": label, **strip(r)} for r in rows]
    for rep in REPS[best["input"]] + (["emb"] if args.embeddings else []):
        if rep != best["rep"]:
            r = best_where(input=best["input"], rep=rep, model=best["model"]) \
                or best_where(input=best["input"], rep=rep)
            if r:
                ablation.append({"component": "representation", "variant": REP_NAMES[rep], **strip(r)})
    for model in ["majority", *GRID]:
        if model != best["model"]:
            r = (next((x for x in grid_rows if x["model"] == "majority" and x["input"] == best["input"]), None)
                 if model == "majority" else best_where(input=best["input"], rep=best["rep"], model=model))
            if r:
                ablation.append({"component": "classifier", "variant": MODEL_NAMES[model], **strip(r)})
    for field in args.inputs:
        if field != best["input"]:
            r = (best_where(input=field, rep=best["rep"], model=best["model"])
                 or best_where(input=field, model=best["model"]) or best_where(input=field))
            if r:
                ablation.append({"component": "input", "variant": INPUT_NAMES[field], **strip(r)})
    for row in ablation:
        row["delta"] = round(row["cv_macro_f1"] - best["cv_macro_f1"], 4)

    # ---- most informative terms of the best configuration ------------------ #
    top_terms = {}
    if best["rep"] != "emb":
        log("most informative terms of the best configuration ...")
        rows = data.rows("dev", best["input"])
        vec = make_vectorizer(best["rep"], args.min_df, args.max_features)
        X = vec.fit_transform(data.texts(rows, best["input"], best["rep"],
                                         PIPELINES.get(best["prep"], prep)))
        clf = make_model(best["model"], best["params"], args.seed).fit(
            X, np.array([r["label"] for r in rows]))
        names = vec.get_feature_names_out()
        weights = (clf.coef_ if hasattr(clf, "coef_")
                   else clf.feature_log_prob_ - clf.feature_log_prob_.mean(axis=0))
        for i, lab in enumerate(clf.classes_):
            top_idx = np.argsort(weights[i])[::-1][:args.top_terms]
            top_terms[lab] = [(str(names[j]), round(float(weights[i][j]), 3)) for j in top_idx]

    # ---- configurations to evaluate on the test set ----------------------- #
    selected = [best]
    for model in GRID:
        r = best_where(input=best["input"], rep=best["rep"], model=model)
        if r:
            selected.append(r)
    for field in args.inputs:
        r = best_where(input=field)
        if r:
            selected.append(r)
    if args.embeddings:
        r = best_where(input=best["input"], rep="emb") or best_where(rep="emb")
        if r:
            selected.append(r)
    seen, uniq = set(), []
    for r in selected:
        if key_of(r) not in seen:
            seen.add(key_of(r))
            uniq.append(strip(r))
    uniq.append({"input": best["input"], "rep": "-", "prep": "-", "model": "majority",
                 "params": {}, "cv_macro_f1": next(
                     x["cv_macro_f1"] for x in grid_rows
                     if x["model"] == "majority" and x["input"] == best["input"])})

    # ---- write ------------------------------------------------------------- #
    fields = ["input", "rep", "prep", "model", "params", "cv_macro_f1", "cv_macro_f1_std",
              "cv_accuracy", "fit_seconds_per_fold", "fold_f1"]
    for name, rows in (("cv_preprocessing.csv", prep_rows), ("cv_results.csv", grid_rows)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in sorted(rows, key=lambda r: -r["cv_macro_f1"]):
                w.writerow({**r, "params": json.dumps(r["params"]), "fold_f1": json.dumps(r["fold_f1"])})
    with (OUT / "ablation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["component", "variant", *fields, "delta"],
                           extrasaction="ignore")
        w.writeheader()
        for r in ablation:
            w.writerow({**r, "params": json.dumps(r["params"]), "fold_f1": json.dumps(r["fold_f1"])})
    with (OUT / "oof_best.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "true", "predicted"])
        truth = {r["id"]: r["label"] for r in data.dev}
        for i, p in best["_oof"].items():
            w.writerow([i, truth[i], p])
    info = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "options": {k: v for k, v in vars(args).items() if k != "func"},
            "dev_rulings": len(data.dev),
            "dev_classes": dict(Counter(r["label"] for r in data.dev)),
            "preprocessing": {"chosen": chosen_name,
                              "mean_cv_macro_f1": {n: round(float(np.mean(v)), 4)
                                                   for n, v in by_prep.items()}},
            "best": strip(best), "top_terms": top_terms, "selected_for_test": uniq,
            "runtime_minutes": round((time.monotonic() - t_start) / 60, 1),
            "peak_memory_mb": peak_memory_mb(), "hardware": hardware()}
    (OUT / "cv.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    write_tab_ablation(ablation)
    write_tab_preprocessing(prep_rows, chosen_name)

    print(f"\nPre-processing (summaries, CV macro-F1, mean of {len(PREP_MODELS)} models):")
    for n in order:
        if n in by_prep:
            print(f"  {n:<32} {np.mean(by_prep[n]):.4f}{'   <- chosen' if n == chosen_name else ''}")
    print("\nBest per input and representation (CV macro-F1 mean ± sd):")
    for field in args.inputs:
        for rep in REPS[field] + (["emb"] if args.embeddings else []):
            r = best_where(input=field, rep=rep)
            if r:
                print(f"  {field:<10} {rep:<7} {r['model']:<14} {json.dumps(r['params']):<16} "
                      f"{r['cv_macro_f1']:.4f} ± {r['cv_macro_f1_std']:.4f}")
    print("\nAblation (change from the best, CV macro-F1):")
    for r in ablation:
        print(f"  {r['component']:<15} {r['variant']:<38} {r['cv_macro_f1']:.4f}  {r['delta']:+.4f}")
    if top_terms:
        print(f"\nMost informative terms of the best configuration (check: no section or judge names):")
        for lab, terms in top_terms.items():
            print(f"  {lab:<9} " + ", ".join(t for t, _ in terms))
    print(f"\nconfigurations for the test set: {len(uniq)}; done in {info['runtime_minutes']} min")
    print("next, only when everything else is settled: python scripts/classification/classify.py test")


# --------------------------------------------------------------------------- #
# Test 
# --------------------------------------------------------------------------- #

def top_features(clf, vec, x_row, pred: str, k: int = 8) -> str:
    """Terms of this ruling that pushed most towards the predicted class (linear models).

    Returns: the terms with their contributions, e.g. 'CPP(0.23) arguido(0.14)'.
    Called by: cmd_test(), for errors.csv, and demo.analyse(), for the words shown on
      the demo page.
    """
    classes = list(clf.classes_)
    ci_ = classes.index(pred)
    if hasattr(clf, "coef_"):
        w = clf.coef_[ci_]
    elif hasattr(clf, "feature_log_prob_"):
        w = clf.feature_log_prob_[ci_] - clf.feature_log_prob_.mean(axis=0)
    else:
        return ""
    row = x_row.tocoo()
    contrib = sorted(zip(row.col, row.data * w[row.col]), key=lambda t: -t[1])[:k]
    names = vec.get_feature_names_out()
    return " ".join(f"{names[c]}({v:.2f})" for c, v in contrib if v > 0)


def plot_confusion(cm: np.ndarray, out: Path) -> None:
    """Draw the confusion matrix (counts and row shares) and save it as a PDF.

    Called by: cmd_test(), for report/figures/confusion.pdf (Fig. 2).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#86b6ef", "#2a78d6", "#0d366b"])
    share = cm / np.maximum(1, cm.sum(axis=1, keepdims=True))
    fig, ax = plt.subplots(figsize=(3.0, 2.5))
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    names = [LABEL_NAMES[lab] for lab in LABELS]
    ax.set_xticks(range(len(LABELS)), names)
    ax.set_yticks(range(len(LABELS)), names)
    ax.set_xlabel("Predicted area")
    ax.set_ylabel("True area")
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{cm[i, j]}\n{100 * share[i, j]:.1f}%", ha="center", va="center",
                    fontsize=7, color="white" if share[i, j] > 0.55 else "#0b0b0b")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(LABELS)), minor=True)
    ax.set_yticks(np.arange(-.5, len(LABELS)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    fig.tight_layout(pad=0.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def cmd_test(args) -> None:
    """Refit the configurations fixed before the test on the whole development set and
    evaluate them once on the test set: macro-F1 with bootstrap intervals, paired
    differences, per-class scores, confusion matrix, errors, time and memory. Refuses to
    run twice unless --force.

    Calls: Data, make_vectorizer(), make_model(), embed(), get_text() and Prep
      (preprocess.py), codes(), scores_from_cm(), bootstrap_f1(), ci(), top_features(),
      plot_confusion(), write_tab_test(), write_macros(), key_of(), hardware(),
      peak_memory_mb() and log().
    Called by: main(), for `classify.py test`.
    """
    import joblib

    cv_path, done_path = OUT / "cv.json", OUT / "test_done.json"
    if not cv_path.exists():
        sys.exit("results/classification/cv.json not found: run `python scripts/classification/classify.py cv` first")
    if done_path.exists() and not args.force:
        sys.exit(f"the test set was already used ({json.loads(done_path.read_text())['at']}).\n"
                 "It is used once. To run again anyway: --force (and say so in the paper).")
    cv = json.loads(cv_path.read_text(encoding="utf-8"))
    opts = cv["options"]
    for k in ("min_df", "max_features", "seed", "embeddings", "max_chunks"):
        setattr(args, k, opts.get(k))
    t_start = time.monotonic()
    data = Data(opts["folds"], opts["seed"])
    log(f"{len(data.dev)} development and {len(data.test)} test rulings")

    results, preds = [], {}
    best_key = key_of(cv["best"])
    best_art = None
    for c in cv["selected_for_test"]:
        field, rep, model = c["input"], c["rep"], c["model"]
        dev_rows, test_rows = data.rows("dev", field), data.rows("test", field)
        y_dev = np.array([r["label"] for r in dev_rows])
        y_test = np.array([r["label"] for r in test_rows])
        t0 = time.monotonic()
        vec = None
        if model == "majority":
            Xdev, Xtest = np.zeros((len(dev_rows), 1)), np.zeros((len(test_rows), 1))
            infer_prep = 0.0
        elif rep == "emb":
            X = embed(dev_rows + test_rows, field, args.embeddings, args.max_chunks)
            if X is None:
                log(f"  skipped {key_of(c)}: sentence-transformers not installed")
                continue
            Xdev, Xtest = X[0][:len(dev_rows)], X[0][len(dev_rows):]
            infer_prep = X[1] * len(test_rows)          
        else:
            prep = PIPELINES[c["prep"]] if c["prep"] != "-" else PIPELINES[cv["preprocessing"]["chosen"]]
            vec = make_vectorizer(rep, args.min_df, args.max_features)
            Xdev = vec.fit_transform(data.texts(dev_rows, field, rep, prep))
            t1 = time.monotonic()
            raw_test = [get_text(r, field) for r in test_rows]
            if rep == "char25":
                docs_test = raw_test
            else:
                prep.prepare(raw_test)
                docs_test = prep.transform(raw_test)
            Xtest = vec.transform(docs_test)
            infer_prep = time.monotonic() - t1
        clf = make_model(model, c["params"], args.seed).fit(Xdev, y_dev)
        train_s = time.monotonic() - t0 - (infer_prep if vec is not None else 0)
        t1 = time.monotonic()
        pred = clf.predict(Xtest)
        infer_s = time.monotonic() - t1 + infer_prep
        k = key_of(c)
        preds[k] = dict(zip((r["id"] for r in test_rows), pred))
        cm = confusion_matrix(y_test, pred, labels=list(LABELS))
        p, r_, f = scores_from_cm(cm)
        buf = io.BytesIO()
        joblib.dump({"config": c, "vectorizer": vec, "model": clf}, buf)
        results.append({**c, "key": k, "test_rulings": len(test_rows),
                        "macro_f1": round(float(f.mean()), 4),
                        "accuracy": round(float((pred == y_test).mean()), 4),
                        "per_class": {lab: {"precision": round(float(p[i]), 4),
                                            "recall": round(float(r_[i]), 4),
                                            "f1": round(float(f[i]), 4), "support": int(cm[i].sum())}
                                      for i, lab in enumerate(LABELS)},
                        "confusion_matrix": cm.tolist(),
                        "cost": {"train_seconds": round(train_s, 2),
                                 "inference_seconds": round(infer_s, 2),
                                 "inference_ms_per_ruling": round(1000 * infer_s / max(1, len(test_rows)), 2),
                                 "model_mb": round(len(buf.getvalue()) / 2 ** 20, 2),
                                 "features": int(Xdev.shape[1])}})
        log(f"  {field:<9} {rep:<6} {model:<13} {json.dumps(c['params']):<14} "
            f"test macro-F1 {results[-1]['macro_f1']:.4f}")
        if k == best_key:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            (MODELS_DIR / "area_best.joblib").write_bytes(buf.getvalue())
            best_art = (vec, clf, Xtest, test_rows, pred)

    # ---- uncertainty: bootstrap over the test rulings --------------------- #
    rng = np.random.default_rng(args.seed)
    truth = {r["id"]: r["label"] for r in data.test}
    best_res = next(r for r in results if r["key"] == best_key)
    for res in results:
        ids = list(preds[res["key"]])
        yc = codes([truth[i] for i in ids])
        pc = codes([preds[res["key"]][i] for i in ids])
        idx = rng.integers(0, len(ids), size=(args.bootstrap, len(ids)))
        b = bootstrap_f1(yc, pc, idx)
        res["macro_f1_ci95"] = ci(b[:, 0])
        for j, lab in enumerate(LABELS):
            res["per_class"][lab]["f1_ci95"] = ci(b[:, j + 1])
    for res in results:
        if res["key"] == best_key:
            continue
        ids = sorted(set(preds[res["key"]]) & set(preds[best_key]))
        yc = codes([truth[i] for i in ids])
        pb = codes([preds[best_key][i] for i in ids])
        po = codes([preds[res["key"]][i] for i in ids])
        idx = rng.integers(0, len(ids), size=(args.bootstrap, len(ids)))
        d = bootstrap_f1(yc, pb, idx)[:, 0] - bootstrap_f1(yc, po, idx)[:, 0]
        res["difference_to_best"] = {"rulings": len(ids), "mean": round(float(d.mean()), 4),
                                     "ci95": ci(d), "share_best_not_better": round(float((d <= 0).mean()), 4)}

    # ---- errors for the failure analysis ------------------------- #
    vec, clf, Xtest, test_rows, pred = best_art
    errors = []
    for i, (r, p) in enumerate(zip(test_rows, pred)):
        if p != r["label"]:
            errors.append({"source": "test", "id": r["id"], "url": r["url"], "date": r["date"],
                           "true": r["label"], "predicted": p,
                           "top_terms": top_features(clf, vec, Xtest[i], p) if vec is not None else "",
                           "summary": r["summary"][:500].replace("\n", " "),
                           "category": "", "notes": ""})
    if len(errors) < 30 and (OUT / "oof_best.csv").exists():
        dev_by_id = {r["id"]: r for r in data.dev}
        with (OUT / "oof_best.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["true"] != row["predicted"] and len(errors) < 60:
                    r = dev_by_id[row["id"]]
                    errors.append({"source": "dev (out-of-fold)", "id": r["id"], "url": r["url"],
                                   "date": r["date"], "true": row["true"],
                                   "predicted": row["predicted"], "top_terms": "",
                                   "summary": r["summary"][:500].replace("\n", " "),
                                   "category": "", "notes": ""})

    cols = ["source", "id", "url", "date", "true", "predicted", "top_terms", "category", "notes"]
    for path, fields in ((OUT / "errors.csv", cols),
                         (RAW / "errors_with_text.csv", cols[:-2] + ["summary"] + cols[-2:])):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(errors)

    plot_confusion(np.array(best_res["confusion_matrix"]), FIG_DIR / "confusion.pdf")
    report = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "test_rulings": len(data.test), "test_classes": dict(Counter(truth.values())),
              "best": best_key, "results": results, "bootstrap_resamples": args.bootstrap,
              "errors_file_rows": len(errors),
              "runtime_minutes": round((time.monotonic() - t_start) / 60, 1),
              "peak_memory_mb": peak_memory_mb(), "hardware": hardware()}
    (OUT / "test.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    done_path.write_text(json.dumps({"at": report["generated_at"], "forced": bool(args.force)}),
                         encoding="utf-8")
    write_tab_test(results, best_key)
    write_macros(results, best_res, cv)

    print(f"\n{'Input':<10} {'Repr.':<7} {'Classifier':<14} {'CV':>7} {'Test macro-F1 [95% CI]':>28} {'ms/ruling':>10}")
    for r in sorted(results, key=lambda r: -r["macro_f1"]):
        print(f"{r['input']:<10} {r['rep']:<7} {r['model']:<14} {r['cv_macro_f1']:>7.4f} "
              f"{r['macro_f1']:>9.4f} [{r['macro_f1_ci95'][0]:.4f}, {r['macro_f1_ci95'][1]:.4f}]"
              f"{r['cost']['inference_ms_per_ruling']:>10}{'   <- best by CV' if r['key'] == best_key else ''}")
    print("\nPer class (best by CV): " + ", ".join(
        f"{LABEL_NAMES[lab]} F1 {best_res['per_class'][lab]['f1']:.3f}" for lab in LABELS))
    print(f"Errors for Step 8: results/classification/errors.csv ({len(errors)} rows; "
          "with the summaries: dataset/raw/errors_with_text.csv)")
    print(f"done in {report['runtime_minutes']} min; tables in report/generated/, "
          "figure report/figures/confusion.pdf")


# --------------------------------------------------------------------------- #
# LaTeX
# --------------------------------------------------------------------------- #

def tex_params(params: dict) -> str:
    """Returns: the hyperparameters in LaTeX, e.g. '$\\alpha=0.1$'.
    Called by: write_tab_test().
    """
    names = {"alpha": "\\alpha"}
    return ", ".join("$" + names.get(k, k) + f"={v:g}$" for k, v in params.items())


def write_tab_preprocessing(rows: list[dict], chosen: str) -> None:
    """Write report/generated/tab_cv_preprocessing.tex (Table 3): CV macro-F1 of each pre-
    processing pipeline, with the chosen one in bold.

    Called by: cmd_cv().
    """
    by = defaultdict(dict)
    for r in rows:
        by[r["prep"]][r["model"]] = r
    names = {"tokens": "Tokenisation only", "tokens+lower": "+ lower case",
             "tokens+lower+stop": "+ stopwords (NLTK)", "tokens+lower+stop+legal": "+ legal stopwords",
             "tokens+lower+stop+legal+stem": "+ stemming (RSLP)",
             "tokens+lower+stop+legal+lemma": "+ lemmas (spaCy), instead of stems"}
    lines = ["% Generated by scripts/classification/classify.py cv -- do not edit by hand.",
             "\\begin{table}", "\\centering",
             "\\caption{Pre-processing pipelines on the summaries: 5-fold CV macro-F1 on the "
             "development set (mean $\\pm$ standard deviation over the folds), TF-IDF of words. "
             "The chosen pipeline is in bold.}\\label{tab:cv-preprocessing}",
             "\\begin{tabular}{|l|c|c|}", "\\hline",
             "Pipeline & Logistic regression & Linear SVM\\\\", "\\hline"]
    for p in STEPS:
        if p.name not in by:
            continue
        cells = []
        for m in ("logreg", "linear_svm"):
            r = by[p.name].get(m)
            cells.append(f"{r['cv_macro_f1']:.3f} $\\pm$ {r['cv_macro_f1_std']:.3f}" if r else "--")
        name = names.get(p.name, p.name)
        if p.name == chosen:
            name = "\\textbf{" + name + "}"
        lines.append(name + " & " + " & ".join(cells) + "\\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    (GEN_DIR / "tab_cv_preprocessing.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_ablation(rows: list[dict]) -> None:
    """Write report/generated/tab_ablation.tex (Table 7): the best configuration with one
    component changed at a time.

    Called by: cmd_cv().
    """
    best = rows[0]
    lines = ["% Generated by scripts/classification/classify.py cv -- do not edit by hand.",
             "\\begin{table}", "\\centering",
             "\\caption{Ablation on the development set (5-fold CV macro-F1): the best "
             f"configuration ({INPUT_NAMES[best['input']].lower()}, {REP_NAMES[best['rep']]}, "
             f"{MODEL_NAMES[best['model']].lower()}) with one component changed at a time; "
             "$\\Delta$ is the change from the best.}\\label{tab:ablation}",
             "\\begin{tabular}{|l|l|c|r|}", "\\hline",
             "Component & Variant & Macro-F1 & $\\Delta$\\\\", "\\hline"]
    last = None
    for r in rows:
        comp = r["component"].capitalize() if r["component"] != last else ""
        if r["component"] != last and last is not None:
            lines.append("\\hline")
        last = r["component"]
        delta = "--" if r["component"] == "best" else f"{r['delta']:+.3f}"
        lines.append(f"{comp} & {r['variant']} & {r['cv_macro_f1']:.3f} $\\pm$ "
                     f"{r['cv_macro_f1_std']:.3f} & {delta}\\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    (GEN_DIR / "tab_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_test(results: list[dict], best_key: str) -> None:
    """Write report/generated/tab_classification.tex (Table 4: test results of the fixed
    configurations) and report/generated/tab_perclass.tex (Table 5: per-class results of
    the chosen one), as two files so each can be placed on its own in the text.

    Calls: tex_params().
    Called by: cmd_test().
    """
    lines = ["% Generated by scripts/classification/classify.py test -- do not edit by hand.",
             "\\begin{table}[H]", "\\centering",
             "\\caption{Area-of-law classification. CV: 5-fold macro-F1 on the development "
             "set, used to choose every configuration. Test: macro-F1 on the test set (rulings "
             "of 2026), evaluated once, with a 95\\% bootstrap interval. Inference includes "
             "pre-processing. The configuration chosen by CV is in bold. Log.\\ reg.: logistic regression; Compl.\\ NB: Complement Naive Bayes.}\\label{tab:classification}",
             "\\resizebox{\\textwidth}{!}{%",
             "\\begin{tabular}{|l|l|l|c|c|r|}", "\\hline",
             "Input & Representation & Classifier & CV & Test [95\\% CI] & ms/ruling\\\\", "\\hline"]
    order = {"majority": 0}
    for r in sorted(results, key=lambda r: (order.get(r["model"], 1), r["input"], -r["macro_f1"])):
        test = f"{r['macro_f1']:.3f} [{r['macro_f1_ci95'][0]:.3f}, {r['macro_f1_ci95'][1]:.3f}]"
        cvv = f"{r['cv_macro_f1']:.3f}"
        if r["key"] == best_key:
            test, cvv = f"\\textbf{{{test}}}", f"\\textbf{{{cvv}}}"
        model = SHORT_MODEL[r["model"]] + (f" ({tex_params(r['params'])})" if r["params"] else "")
        lines.append(f"{SHORT_INPUT[r['input']] if r['model'] != 'majority' else '--'} & "
                     f"{REP_NAMES.get(r['rep'], '--')} & {model} & {cvv} & {test} & "
                     f"{r['cost']['inference_ms_per_ruling'] if r['model'] != 'majority' else '--'}\\\\")
    lines += ["\\hline", "\\end{tabular}}", "\\end{table}"]
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    (GEN_DIR / "tab_classification.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    best = next(r for r in results if r["key"] == best_key)
    lines = ["% Generated by scripts/classification/classify.py test -- do not edit by hand.",
             "\\begin{table}[H]", "\\centering",
             "\\caption{Per-class results of the configuration chosen by CV on the test set "
             "(F1 with a 95\\% bootstrap interval).}\\label{tab:perclass}",
             "\\begin{tabular}{|l|c|c|c|r|}", "\\hline",
             "Area & Precision & Recall & F1 [95\\% CI] & Rulings\\\\", "\\hline"]
    for lab in LABELS:
        pc = best["per_class"][lab]
        lines.append(f"{LABEL_NAMES[lab]} & {pc['precision']:.3f} & {pc['recall']:.3f} & "
                     f"{pc['f1']:.3f} [{pc['f1_ci95'][0]:.3f}, {pc['f1_ci95'][1]:.3f}] & {pc['support']}\\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    (GEN_DIR / "tab_perclass.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_macros(results: list[dict], best: dict, cv: dict) -> None:
    """Write report/generated/classification_macros.tex: LaTeX macros (e.g. \\clsBestTest)
    with the test numbers quoted in the text of the paper.

    Called by: cmd_test(), so the paper always shows the numbers of the last run.
    """
    maj = next((r for r in results if r["model"] == "majority"), None)
    m = {
        "clsBestInput": INPUT_NAMES[best["input"]].lower(),
        "clsBestRep": REP_NAMES[best["rep"]],
        "clsBestModel": MODEL_NAMES[best["model"]].lower(),
        "clsBestCV": f"{best['cv_macro_f1']:.3f}",
        "clsBestTest": f"{best['macro_f1']:.3f}",
        "clsBestLow": f"{best['macro_f1_ci95'][0]:.3f}",
        "clsBestHigh": f"{best['macro_f1_ci95'][1]:.3f}",
        "clsBestAcc": f"{best['accuracy']:.3f}",
        "clsMajorityTest": f"{maj['macro_f1']:.3f}" if maj else "--",
        "clsPrep": cv["preprocessing"]["chosen"].replace("tokens+", "").replace("+", ", "),
        "clsTrainSeconds": f"{best['cost']['train_seconds']:.0f}",
        "clsMsPerRuling": f"{best['cost']['inference_ms_per_ruling']:.1f}",
        "clsTestRulings": f"{best['test_rulings']:,}".replace(",", "\\,"),
    }
    for lab in LABELS:
        m[f"clsFone{LABEL_NAMES[lab]}"] = f"{best['per_class'][lab]['f1']:.3f}"
    lines = ["% Generated by scripts/classification/classify.py test -- do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    (GEN_DIR / "classification_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #

def main() -> None:
    """Command line with two subcommands: `cv` (cross-validation on the development set)
    and `test` (the test set, once).

    Calls: cmd_cv() or cmd_test().
    Called by: the command line (python scripts/classification/classify.py cv|test, make
      cv / make test).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cv = sub.add_parser("cv", help="cross-validation on the development set")
    cv.add_argument("--inputs", nargs="+", default=INPUTS, choices=INPUTS)
    cv.add_argument("--folds", type=int, default=5)
    cv.add_argument("--seed", type=int, default=42)
    cv.add_argument("--min-df", type=int, default=2)
    cv.add_argument("--max-features", type=int, default=200_000)
    cv.add_argument("--embeddings", metavar="MODEL",
                    help="also evaluate sentence embeddings from this sentence-transformers "
                         "model (best on a GPU)")
    cv.add_argument("--embed-full-text", action="store_true",
                    help="also embed the full texts (slow)")
    cv.add_argument("--top-terms", type=int, default=20,
                    help="most informative terms per class to list (default: 20)")
    cv.add_argument("--max-chunks", type=int, default=16,
                    help="pieces encoded per text (each fits the encoder; 16 x 124 tokens "
                         "covers the first 1,000 words)")
    cv.set_defaults(func=cmd_cv)
    te = sub.add_parser("test", help="evaluate the chosen configurations on the test set, once")
    te.add_argument("--bootstrap", type=int, default=1000)
    te.add_argument("--force", action="store_true", help="run even if the test set was already used")
    te.set_defaults(func=cmd_test)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
