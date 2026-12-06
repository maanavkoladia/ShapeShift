# ShapeShift final project report

The compiled report is `ShapeShift_Final_Report.pdf` (12 pages: 7.5-page body + references + 4 pages of appendices).
The LaTeX entry point is `main.tex`. Section files are in `sections/`, and figures are in `figures/`.
Figures 1, 3 and 4 are drawn in TikZ. Figure 2 is copied from `results_study128/plots/`.

Build from this directory:

    latexmk -pdf main.tex        # or: tectonic main.tex
    cp main.pdf ShapeShift_Final_Report.pdf

The structure follows the seven required headings of `../ProjectReport-379K.pdf` (10-page body limit).
Every number cites its source file in the repository.

`old/` holds the 19-page pre-revision version (2026-12-05) for diffing. Build it with `cd old && latexmk -pdf main.tex`.

Before submission:
- Add each member's EID to the author block in `main.tex`.
- Confirm the contribution table in `sections/team.tex`.
- Tag the submitted commit and update section 7.
