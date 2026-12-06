# Build: make            (regenerates plots, then slides.pdf)
#        make slides.pdf (slides only)
PY ?= .venv/bin/python   # relative to the repo root

all: plots slides.pdf

plots:
	cd .. && $(PY) presentation/figures/make_plots.py

slides.pdf: slides.tex figures/*.png
	latexmk -pdf -interaction=nonstopmode -halt-on-error slides.tex

clean:
	latexmk -C slides.tex

.PHONY: all plots clean
