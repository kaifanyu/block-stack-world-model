PYTHON ?= python3
MPLCONFIGDIR ?= /tmp/final-report-mpl
export MPLCONFIGDIR

.PHONY: report preparation figures video-figures aggregate
report:
	mkdir -p build
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
	bibtex build/main
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
	cp build/main.pdf report_draft.pdf

preparation:
	mkdir -p build
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build planning/preparation.tex
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build planning/preparation.tex
	cp build/preparation.pdf planning/preparation.pdf

figures:
	$(PYTHON) figures/gen_fig_official_tradeoff.py
	$(PYTHON) figures/gen_fig_data_pipeline.py
	$(PYTHON) figures/gen_fig_results.py
	$(PYTHON) figures/gen_fig_encoder.py

video-figures:
	@test -n "$(REPORT_WORKSPACE)" || (echo "Set REPORT_WORKSPACE to the original experiment workspace"; exit 1)
	REPORT_WORKSPACE="$(REPORT_WORKSPACE)" $(PYTHON) figures/gen_fig_ood_layouts.py
	REPORT_WORKSPACE="$(REPORT_WORKSPACE)" $(PYTHON) figures/failure_montage.py

aggregate:
	REPORT_WORKSPACE="$(REPORT_WORKSPACE)" $(PYTHON) scripts/aggregate_official.py
