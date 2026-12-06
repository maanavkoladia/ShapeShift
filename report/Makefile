# Build the ShapeShift report.
#   make        -> main.pdf (local preview)
#   make clean  -> remove local build artifacts
PDF = main.pdf
SRC = main.tex $(wildcard sections/*.tex) $(wildcard figures/*)

all: $(PDF)

$(PDF): $(SRC)
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

clean:
	latexmk -C main.tex
	rm -f $(PDF)

.PHONY: all clean
