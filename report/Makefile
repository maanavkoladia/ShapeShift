# Build the ShapeShift report.
#   make        -> ShapeShift_Final_Report.pdf
#   make clean  -> remove build artifacts and the PDFs
PDF = ShapeShift_Final_Report.pdf
SRC = main.tex $(wildcard sections/*.tex) $(wildcard figures/*)

all: $(PDF)

$(PDF): $(SRC)
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
	cp main.pdf $(PDF)

clean:
	latexmk -C main.tex
	rm -f $(PDF)

.PHONY: all clean
