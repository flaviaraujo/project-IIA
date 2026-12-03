"""95% intervals for per-class precision and recall of the chosen classifier.

`classify.py test` gives a bootstrap interval for macro-F1 and per-class F1
only. This script adds precision and recall without touching the test set
again: the predictions of the chosen configuration are its test labels
(dataset/jtrp_labels.csv) except for the test errors in
results/classification/errors.csv. It redraws the same 1,000 bootstrap
resamples as `classify.py test` (same seed and order of rulings) and stops if
it does not reproduce the intervals in test.json. It also gives the exact
binomial (Clopper-Pearson) interval, which stays informative when a class has
no errors and every resample gives the same value.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/
from paths import DATASET, GEN_DIR, RESULTS_CLASSIFICATION

LABELS = ("civil", "criminal", "labour")
SEED = 42


def rows(path):
    """Read a CSV file (with or without a BOM).

    Returns: a list of dicts, one per row.
    Called by: main(), for the split, the labels and errors.csv.
    """
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def scores(cm):
    """Per-class precision, recall and F1 from a confusion matrix (rows = true).

    Returns: three arrays (precision, recall, F1), one value per class.
    Called by: main(), for the test set and for each bootstrap resample.
    """
    tp = np.diag(cm).astype(float)
    pred, true = cm.sum(axis=0), cm.sum(axis=1)
    p = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    r = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
    return p, r, f


def ci(values):
    """Returns: the 2.5th and 97.5th percentiles of the bootstrap values (the 95%
      interval).
    Called by: main(), for each class and measure.
    """
    return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)]


def clopper_pearson(successes, n, alpha=0.05):
    """Exact binomial 95% interval for a proportion, used where the bootstrap cannot vary
    (criminal precision is 1.000 in every resample).

    Returns: [low, high].
    Called by: main().
    """
    low = beta.ppf(alpha / 2, successes, n - successes + 1) if successes > 0 else 0.0
    high = beta.ppf(1 - alpha / 2, successes + 1, n - successes) if successes < n else 1.0
    return [round(float(low), 4), round(float(high), 4)]


def main():
    """Rebuild the test predictions of the chosen classifier from the labels and
    errors.csv, check them against test.json, and write per-class precision, recall and
    F1 with bootstrap intervals to results/classification/per_class_ci.json and
    report/generated/tab_perclass_ci.tex.

    Calls: rows(), scores(), ci(), clopper_pearson() and the nested cell().
    Called by: the command line (python scripts/classification/per_class_ci.py, make
      per-class).
    """
    test = json.loads((RESULTS_CLASSIFICATION / "test.json").read_text(encoding="utf-8"))
    best = next(r for r in test["results"] if r["key"] == test["best"])
    split = {r["id"]: r["split"] for r in rows(DATASET / "jtrp_split.csv")}
    labels = [(r["id"], r["label"]) for r in rows(DATASET / "jtrp_labels.csv")]  # corpus order
    test_ids = [(i, lab) for i, lab in labels if split.get(i) == "test" and lab in LABELS]
    wrong = {e["id"]: e["predicted"] for e in rows(RESULTS_CLASSIFICATION / "errors.csv")
             if e["source"] == "test"}
    y_true = np.array([LABELS.index(lab) for _, lab in test_ids])
    y_pred = np.array([LABELS.index(wrong.get(i, lab)) for i, lab in test_ids])
    k = len(LABELS)
    cm = np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)
    if cm.tolist() != best["confusion_matrix"]:
        sys.exit("The rebuilt predictions do not give the confusion matrix of test.json")

    n_boot = test["bootstrap_resamples"]
    idx = np.random.default_rng(SEED).integers(0, len(test_ids), size=(n_boot, len(test_ids)))
    boot = np.empty((n_boot, 3, k))                      # precision, recall, F1 per resample
    for b, i in enumerate(idx):
        boot[b] = scores(np.bincount(y_true[i] * k + y_pred[i], minlength=k * k).reshape(k, k))
    if ci(boot[:, 2].mean(axis=1)) != best["macro_f1_ci95"] or any(
            ci(boot[:, 2, j]) != best["per_class"][lab]["f1_ci95"] for j, lab in enumerate(LABELS)):
        sys.exit("The resamples do not reproduce the F1 intervals of test.json")

    p, r, f = scores(cm)
    out = {"configuration": best["key"], "test_rulings": len(test_ids),
           "bootstrap_resamples": n_boot, "seed": SEED,
           "check": "same resamples as classify.py test: macro-F1 and per-class F1 intervals reproduced",
           "per_class": {}}
    for j, lab in enumerate(LABELS):
        out["per_class"][lab] = {
            "support": int(cm[j].sum()), "predicted": int(cm[:, j].sum()),
            "precision": round(float(p[j]), 4), "precision_ci95": ci(boot[:, 0, j]),
            "precision_exact_ci95": clopper_pearson(int(cm[j, j]), int(cm[:, j].sum())),
            "recall": round(float(r[j]), 4), "recall_ci95": ci(boot[:, 1, j]),
            "recall_exact_ci95": clopper_pearson(int(cm[j, j]), int(cm[j].sum())),
            "f1": round(float(f[j]), 4), "f1_ci95": ci(boot[:, 2, j])}
    path = RESULTS_CLASSIFICATION / "per_class_ci.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    def cell(value, interval):
        """Returns: a table cell 'value [low, high]'.
        Called by: main(), for the LaTeX table.
        """
        return f"{value:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"

    names = {"civil": "Civil", "criminal": "Criminal", "labour": "Labour"}
    body, notes = [], []
    for lab, c in out["per_class"].items():
        body.append(f"{names[lab]} & {cell(c['precision'], c['precision_ci95'])} & "
                    f"{cell(c['recall'], c['recall_ci95'])} & {cell(c['f1'], c['f1_ci95'])} & "
                    f"{c['support']}\\\\")
        for metric in ("precision", "recall"):
            lo, hi = c[f"{metric}_ci95"]
            if lo == hi:
                e = c[f"{metric}_exact_ci95"]
                notes.append(f"{names[lab]} {metric} is {lo:.3f} in every resample; its exact "
                             f"binomial interval is {e[0]:.3f}--{e[1]:.3f}.")
    tex = ["\\begin{table}", "\\centering",
           "\\caption{Per-class results of the chosen configuration on the test set, with 95\\% "
           "bootstrap intervals over the test rulings. " + " ".join(notes) + "}",
           "\\label{tab:perclass-ci}", "\\small",
           "\\begin{tabular}{|l|c|c|c|r|}", "\\hline",
           "Area & Precision & Recall & F1 & Rulings\\\\", "\\hline", *body, "\\hline",
           "\\end{tabular}", "\\end{table}"]
    (GEN_DIR / "tab_perclass_ci.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    for lab, c in out["per_class"].items():
        print(f"{lab:<9} precision {cell(c['precision'], c['precision_ci95'])}  "
              f"recall {cell(c['recall'], c['recall_ci95'])}")
    print(path.relative_to(GEN_DIR.parent.parent), "and report/generated/tab_perclass_ci.tex")


if __name__ == "__main__":
    main()