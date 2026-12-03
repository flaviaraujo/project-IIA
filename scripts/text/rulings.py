"""Stream the DGSI JSON array and prepare cleaned, labelled ruling summaries."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import DATASET
from text.clean_text import clean_summary, judge_names_re
from text.preprocess import LABELS, LEGAL_STOPWORDS


def rulings():
    """Read dataset/jtrp.json one ruling at a time, without loading the whole file into
    memory.

    Returns: a generator of rulings (dicts).
    Called by: summaries(), extract.py (corpus, evaluation), judging.texts(),
      error_texts.py and demo.py (prepare(), from_corpus()).
    """
    decoder = json.JSONDecoder()
    with (DATASET / "jtrp.json").open(encoding="utf-8-sig") as stream:
        buffer = stream.read(1)
        if buffer != "[":
            raise ValueError("Expected a JSON array")
        buffer = ""
        while True:
            buffer = buffer.lstrip(" \r\n\t,")
            if buffer.startswith("]"):
                return
            try:
                row, end = decoder.raw_decode(buffer)
            except ValueError:
                chunk = stream.read(256 * 1024)
                if not chunk:
                    raise ValueError("Invalid or truncated corpus")
                buffer += chunk
                continue
            yield row
            buffer = buffer[end:]


def rows(path):
    """Read a CSV file (with or without a BOM).

    Returns: a list of dicts, one per row.
    Called by: summaries(), extract.gold_standard(), judging.py (manifest(),
      read_votes()) and similarity.py (prepare(), evaluate()).
    """
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summaries():
    """Cleaned summaries of every labelled ruling, with id, date, case number, URL, split
    and label, for the topics and the similarity search.

    Returns: a list of dicts; rulings with an empty summary are left out.
    Calls: rows() for the labels and split, rulings(), and judge_names_re() and
      clean_summary() (clean_text.py).
    Called by: topics.main(), lda.main(), check_cv_gensim.export(), similarity.main(),
      cost.bench_similarity() and demo.prepare().
    """
    labels = {r["id"]: r["label"] for r in rows(DATASET / "jtrp_labels.csv")}
    splits = {r["id"]: r for r in rows(DATASET / "jtrp_split.csv")}
    docs = []
    for r in rulings():
        if labels.get(r["id"]) in LABELS and r.get("summary"):
            docs.append({k: r[k] for k in ("id", "summary", "judge_rapporteur", "decision_date",
                                           "case_number", "url")} | splits[r["id"]] | {"label": labels[r["id"]]})
    judges = judge_names_re(docs)
    for doc in docs:
        doc["summary"] = clean_summary(doc["summary"], judges)
    return [d for d in docs if d["summary"].strip()]


STOP = sorted(LEGAL_STOPWORDS | set("""
ainda assim aos após aquela aquele aqueles aquelas até bem cada caso com como contra
cuja cujas cujo cujos das dele deles demais depois desde desta deste deve devem
dos duas durante ela elas ele eles em entre era essa esse esta estas este estes está
estão foi foram fosse há isso isto já lhe lhes mais mas mesma mesmas mesmo mesmos
muito nada nem nessa nesse nesta neste nos nós não num numa onde ora outra outras
outro outros para pela pelas pelo pelos perante pois por porque pode podem qual quais
qualquer quando quanto que quem quer são segundo seja sejam sem sempre sendo ser será
seu seus sua suas sob sobre só tal também tem tendo terem ter toda todas todo todos
trata três tudo uma umas uns vez via face parte facto direito sido termos art iii ii iv
""".split()))
STOP = [word for word in STOP if len(word) >= 3 and word.isalpha()]

