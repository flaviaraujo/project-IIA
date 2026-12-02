"""Every file and folder the scripts read or write, in one place.

Scripts import what they need from here instead of building paths
themselves, so moving a file means changing one line:

  from paths import DATASET, RESULTS_CORPUS

Each script adds scripts/ to sys.path before importing this module (see the
top of any script), so it works however the script is started.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"

# Corpus: index, labels and split are in git; the rest (dataset/raw/,
# dataset/*.json) is rebuilt by scripts/data/scrape_dgsi.py and never committed.
DATASET = ROOT / "dataset"
RAW = DATASET / "raw"
CACHE_DIR = RAW / "cache"                  # cleaned rulings, spaCy lemmas
EMB_DIR = RAW / "embeddings"               # sentence embeddings
MODELS_DIR = RAW / "models"                # fitted classifier
ANNOTATION_TEXTS = RAW / "annotation"      # texts shown to the annotators
EXTRACTION_DIR = RAW / "extraction"        # per-ruling extraction output
SIMILARITY_SHEETS = RAW / "similarity"     # judging pages (hold ruling texts)

# Manual annotation (in git).
ANNOTATION = ROOT / "annotation"
CITATIONS = ANNOTATION / "citations"       # sample, gold files, adjudication, guidelines
SIMILARITY = ANNOTATION / "similarity"     # frozen queries and relevance judgements
SIMILARITY_JUDGEMENTS = SIMILARITY / "judgements"  # one CSV per judge
TOPIC_NAMING = ANNOTATION / "topics"     # independent names for the civil topics (RQ2)

# Machine output (in git), one folder per task.
RESULTS = ROOT / "results"
RESULTS_CORPUS = RESULTS / "corpus"
RESULTS_ANNOTATION = RESULTS / "annotation"
RESULTS_CLASSIFICATION = RESULTS / "classification"
RESULTS_TOPICS = RESULTS / "topics"
RESULTS_EXTRACTION = RESULTS / "extraction"
RESULTS_SIMILARITY = RESULTS / "similarity"
RESULTS_COST = RESULTS / "cost"

# Paper: tables and figures written by the scripts.
REPORT = ROOT / "report"
GEN_DIR = REPORT / "generated"
FIG_DIR = REPORT / "figures"
