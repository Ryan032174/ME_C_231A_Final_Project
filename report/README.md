# Report draft

`report.tex` is the 3–5 page report (two-column article). Numbers in red (`\prov{}`) are from runs before the freeze; replace them with the values in the generated tables, then remove the `\prov` wrappers. Red `[TODO]` marks what is still missing (video link, contributions).

Build after `scripts/final_rerun.ps1` has finished:

```powershell
Copy-Item -Recurse ..\results\final\figures, ..\results\final\tables .
latexmk -pdf report.tex
```

Or upload `report.tex` plus the `figures/` and `tables/` folders to Overleaf.
