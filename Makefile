# Commands of the project (run from the repository root, environment active).
#
# First time on a computer (tested with Python 3.14.7):
#   make setup        install the pinned packages, NLTK data and spaCy model
#   make check-env    only check that everything is installed (run by all others)
#
# Main results:
#   make table        the main results table of the paper (1-3.5 h on a CPU:
#                     56 min on an Apple M1 Pro, without the corpus download):
#                     corpus -> labels -> split -> cross-validation -> test set
#   make results      every other result of the paper (~15 min)
#   make paper        build report/main.pdf
#
# One step at a time:
#   make labels | split | cv | test         (test reruns the frozen test set)
#   make stats | zipf | cleaning | preprocess | extraction | lda | topics | per-class
#   make similarity   precision@5 of the similar-ruling search, from the judgements
#   make naming       agreement of the two independent topic names (RQ2)
#   make cost         time and peak memory of topics, extraction and similarity;
#                     NOT in `make results`: the values depend on the computer
#   make agreement    recompute inter-annotator agreement; NOT in `make results`:
#                     the committed values were measured before adjudication
#   make check-cv     optional: compare our c_v with gensim's; NOT in `make results`,
#                     needs a separate Python 3.12 environment (requirements-gensim.txt)
#
# Another Python: make table PY=/path/to/python; the gensim environment for
# check-cv: make check-cv PYG=/path/to/gensim-env/bin/python. Seeds fixed (42), versions
# pinned in requirements.txt, so a rerun gives the same numbers.

PY       ?= python
PYG      ?= $(shell conda run -n gensim-check which python 2>/dev/null || echo python)
EMB      := sentence-transformers/paraphrase-multilingual-mpnet-base-v2
CORPUS   := dataset/jtrp.json
SPACY    := pt_core_news_sm
SPACY_V  := 3.8.0

.PHONY: help setup check-env corpus labels split table cv test results stats \
        zipf cleaning preprocess agreement extraction lda topics per-class \
        similarity naming cost check-cv paper

help:
	@sed -n '1,/^$$/p' Makefile | sed 's/^# \{0,1\}//'

setup:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m nltk.downloader stopwords rslp
	$(PY) -m spacy download $(SPACY)-$(SPACY_V) --direct

# Fails early, with the reason, instead of skipping a model halfway through
# (classify.py skips the embeddings when sentence-transformers cannot be imported).
check-env:
	@$(PY) -c "import sklearn, numpy, nltk, spacy, matplotlib, psutil, joblib, sentence_transformers" \
	  || { echo "missing packages for $(PY): activate the project environment or run 'make setup'"; exit 1; }
	@$(PY) -c "import spacy, sys; sys.exit(spacy.load('$(SPACY)').meta['version'] != '$(SPACY_V)')" 2>/dev/null \
	  || { echo "spaCy model $(SPACY) $(SPACY_V) missing: run 'make setup'"; exit 1; }
	@$(PY) -c "from nltk.corpus import stopwords; from nltk.stem import RSLPStemmer; stopwords.words('portuguese'); RSLPStemmer()" 2>/dev/null \
	  || { echo "NLTK data (stopwords, rslp) missing: run 'make setup'"; exit 1; }

# ---- corpus, labels, split (labels before split: the split reads them) ----- #

$(CORPUS):
	$(PY) scripts/data/scrape_dgsi.py          # ~3 h at 1 request/s; resumable

corpus: $(CORPUS)

labels: check-env corpus
	$(PY) scripts/data/labels.py

# Frozen: with dataset/jtrp_split.csv in git, this checks the split instead of
# writing a new one.
split: labels
	$(PY) scripts/data/split.py

# ---- main results table ------------------------------------------------------ #

cv: split
	$(PY) scripts/classification/classify.py cv --embeddings $(EMB)    # 50 min (M1 Pro) to 3 h

# --force: the committed results/classification/test_done.json marks the test
# set as used; a reproduction reruns the same configurations on purpose.
test: cv
	$(PY) scripts/classification/classify.py test --force

table: test
	@echo "main table: report/generated/tab_classification.tex"
	@echo "compare with the committed results: git diff --stat results/ report/generated/"

# ---- everything else in the paper -------------------------------------------- #

stats: labels
	$(PY) scripts/data/corpus_stats.py

zipf: corpus
	$(PY) scripts/data/zipf.py

cleaning: labels
	$(PY) scripts/text/clean_text.py

preprocess: split
	$(PY) scripts/text/preprocess.py

# Not part of `make results`: the committed results/annotation/agreement*.json
# were measured before adjudication (17 Nov). The gold files were corrected
# afterwards, so a rerun measures agreement after discussion, not the
# independent agreement reported in the paper.
agreement: check-env
	$(PY) scripts/annotation/agreement.py --annotators matilda flavia
	$(PY) scripts/annotation/agreement.py --annotators matilda flavia --set pilot

extraction: split
	$(PY) scripts/extraction/extract.py --evaluate

# LDA first: topics.py reads results/topics/lda.json for the LDA column of
# report/generated/tab_topic_selection.tex.
lda: split
	$(PY) scripts/topics/lda.py

topics: lda
	$(PY) scripts/topics/topics.py

# Optional check of our c_v code against gensim (not in `make results`):
# export runs in the project environment, check in the gensim one.
check-cv: check-env
	$(PY) scripts/topics/check_cv_gensim.py export
	$(PYG) scripts/topics/check_cv_gensim.py check

# Per-class precision and recall intervals, from the committed test results
# (does not read the test set again).
per-class: check-env
	$(PY) scripts/classification/per_class_ci.py

# From the committed judgements (judging.py collect, then tiebreak for the ties).
similarity: check-env
	$(PY) scripts/similarity/similarity.py --evaluate annotation/similarity/judged.csv

# From the committed topic names and their comparison (naming.py sheets, compare).
naming:
	$(PY) scripts/topics/naming.py score

# Not in `make results`: time and memory depend on the computer.
cost: split
	$(PY) scripts/cost.py

results: stats zipf cleaning preprocess extraction topics per-class similarity naming

paper:
	$(MAKE) -C report
