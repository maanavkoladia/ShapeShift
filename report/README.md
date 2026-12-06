# ShapeShift final project report

The compiled report is `ShapeShift_Final_Report.pdf`. Upload `ShapeShift_LaTeX.zip` to Overleaf to edit the same sources.
The LaTeX entry point is `main.tex`. Section files are in `sections/`, and figures are in `figures/`.
The architecture, cycle breakdowns, and RTL boundary diagram are drawn in TikZ. The fixed-array heatmap is copied from `results_study128/plots/`.

Build from this directory:

    latexmk -pdf main.tex        # or: tectonic main.tex
    cp main.pdf ShapeShift_Final_Report.pdf

The report uses the course template's layout and five technical sections, followed by references and appendices.
The performance discussion and appendix point to the repository's benchmark data.

`old/` holds the 19-page pre-revision version (2026-12-05) for diffing. Build it with `cd old && latexmk -pdf main.tex`.

Add each member's EID to the author block in `main.tex` if required for submission.

Regenerate the data figures from the results CSVs with `.venv/bin/python report/figures/make_figures.py` (run from the repository root), then `make` here. `make clean` removes the build files.
