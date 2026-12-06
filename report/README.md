# ShapeShift final project report

The submitted PDF is [team_17_report.pdf](../final%20submission/team_17_report.pdf). Upload [ShapeShift_LaTeX.zip](ShapeShift_LaTeX.zip) to Overleaf to edit the report.
The LaTeX entry point is `main.tex`. Section files are in `sections/`, and figures are in `figures/`.
The architecture, cycle breakdowns, and RTL boundary diagram are drawn in TikZ. The fixed-array heatmap is copied from `results/study128/plots/`.

Build from this directory:

    latexmk -pdf main.tex        # or: tectonic main.tex
The local build writes `main.pdf`. The PDF in `final submission/` is the version selected for submission.

The report uses the course template's layout and five technical sections, followed by references and appendices.
The performance discussion and appendix point to the repository's benchmark data.

Add each member's EID to the author block in `main.tex` if required for submission.

Regenerate the data figures from the results CSVs with `.venv/bin/python report/figures/make_figures.py` (run from the repository root), then `make` here. `make clean` removes the build files.
