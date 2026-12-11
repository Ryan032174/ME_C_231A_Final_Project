# Report

`report.tex` is the 5-page report (two-column article). Every number in it comes from the frozen final rerun (`scripts/final_rerun.ps1` and `scripts/robustness_rerun.ps1`, Dec 8–9 2026, one laptop), except the 12 delay-compensated runs, redone on Dec 11 on the second (Linux) machine after the fix described in the main README, and the second-machine spread (0.27 s), quoted from a separate check (main README, reproducibility section). The two red `[TODO]` marks are the YouTube link (in the abstract, as the course asks) and the Team contributions line.

`figures/` and `tables/` hold the final versions used in the report, so it builds as is:

```
cd report && latexmk -pdf report.tex
```

Or upload `report.tex` with the `figures/` and `tables/` folders to Overleaf.

To regenerate them from the results and copy them here (fails if any input is missing):

```
python scripts/make_report_figures.py --results results/final --robustness results/robustness --copy-to report --strict
```

`video_plan.md` is the 5-minute video timeline (slides and replay scenes).

Only the `.tex` tables regenerate byte-identically on another machine; the PNG figures carry the same data but may differ slightly in font and layout.
