# Build the LNCS report (Springer llncs class, splncs04 BibTeX style).
#
#   make            build main.pdf (pdflatex + bibtex, via latexmk if installed)
#   make watch      rebuild on every save (requires latexmk)
#   make check      report LaTeX/BibTeX warnings and Type 3 fonts (LNCS checklist)
#   make clean      remove auxiliary files (everything in output/)
#
# Auxiliary files (.aux, .bbl, .log, ...) go to $(OUTDIR)/; main.pdf stays here.
#   make distclean  also remove the PDF

MAIN    := main
TEX     := $(MAIN).tex
PDF     := $(MAIN).pdf
BIB     := references.bib
OUTDIR  := output
FIGURES := $(wildcard figures/*)

LATEX   := pdflatex
LFLAGS  := -interaction=nonstopmode -halt-on-error -file-line-error
BIBTEX  := bibtex
LATEXMK := $(shell command -v latexmk 2>/dev/null)
LMKFLAGS = -pdf -auxdir=$(OUTDIR) -emulate-aux-dir -pdflatex="$(LATEX) $(LFLAGS) %O %S"

.PHONY: all pdf watch check clean distclean FORCE

all: pdf

pdf: $(PDF)

# Always hand over to LaTeX: latexmk keeps its own record (in $(OUTDIR)/) of
# what the PDF depends on and rebuilds only when needed, including after
# `make clean`. A plain timestamp rule would see main.pdf newer than main.tex
# and do nothing. Without latexmk, this means a full rebuild every time.
$(PDF): FORCE
	@mkdir -p $(OUTDIR)
ifneq ($(LATEXMK),)
	latexmk $(LMKFLAGS) $(TEX)
else
	$(LATEX) $(LFLAGS) -output-directory=$(OUTDIR) $(TEX)
	-$(BIBTEX) $(OUTDIR)/$(MAIN)
	$(LATEX) $(LFLAGS) -output-directory=$(OUTDIR) $(TEX)
	$(LATEX) $(LFLAGS) -output-directory=$(OUTDIR) $(TEX)
	mv $(OUTDIR)/$(PDF) $(PDF)
endif

watch:
	@mkdir -p $(OUTDIR)
	latexmk $(LMKFLAGS) -pvc $(TEX)

# Springer's submission checklist asks for a build without errors or warnings
# and for no Type 3 fonts in the final PDF.
check: $(PDF)
	@test -f $(OUTDIR)/$(MAIN).log || $(MAKE) -B pdf
	@echo "== LaTeX/BibTeX warnings =="
	@grep -E "Warning|Overfull|Underfull" $(OUTDIR)/$(MAIN).log $(OUTDIR)/$(MAIN).blg || echo "none"
	@echo "== Type 3 fonts =="
	@pdffonts $(PDF) | grep -i "type 3" || echo "none"

# DescriptionTexts.txt is written by llncs.cls with the alt texts of figures;
# it now lands in $(OUTDIR)/, but older builds left one here.
clean:
	rm -rf $(OUTDIR)
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).fls \
	      $(MAIN).fdb_latexmk $(MAIN).synctex.gz DescriptionTexts.txt

distclean: clean
	rm -f $(PDF)
