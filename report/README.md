# Report

`report.tex` is the 5-page report (two-column article). Every number in it comes from the frozen final rerun (`scripts/final_rerun.ps1` and `scripts/robustness_rerun.ps1`, Dec 8–9 2026, one laptop). The two red `[TODO]` marks are the YouTube link (in the abstract, as the course asks) and the Contributions line.

`figures/` and `tables/` hold the final versions used in the report, so it builds as is:

```
latexmk -pdf report.tex
```

Or upload `report.tex` with the `figures/` and `tables/` folders to Overleaf.

To regenerate them from the results:

```
python scripts/make_report_figures.py --results results/final --robustness results/robustness
```

then copy `results/final/figures/{gap_vis3,speed_oschersleben_vis3}.png`, `results/final/tables/{feasibility_summary,terminals_vis3,mismatch}.tex` and `results/robustness/tables/{mc_all_tracks,stress}.tex` here.

`video_plan.md` is the 5-minute video timeline (slides and replay scenes).
