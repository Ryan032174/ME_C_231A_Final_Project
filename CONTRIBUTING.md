# Working on this repo

Five people share one small repo. These rules keep it from becoming a mess.

## 1. Never push to `main`; use a branch and a pull request

```bash
git checkout main
git pull
git checkout -b <name>/<what>          # e.g. james/mixture-prior
# ...work, commit often...
git push -u origin <name>/<what>
```

Open a pull request (PR) on GitHub. One teammate glances at it and merges it.

Keep PRs small: one feature, merged within a day or two. Long-lived branches are where conflicts come from.

Before starting new work, update your branch:

```bash
git checkout main
git pull
git checkout <your-branch>
git merge main
```

## 2. Tests must pass

Run `python -m pytest -q` before opening a PR. Don't merge if any test fails.

If you add a feature, add a quick test for it in `tests/` (seconds, not minutes).

## 3. Each person owns files

| Area | Owner | Files |
|---|---|---|
| Plant, friction field | Jad | `racing_mpc/plant.py`, `racing_mpc/friction.py` |
| Benchmark, final runs | Samuel | `racing_mpc/benchmark.py`, `scripts/run_sweep.py` |
| Information levels, uncertainty | James | `racing_mpc/info.py`, new Monte Carlo scripts |
| Figures, video, replay | Adrien | `racing_mpc/plots.py`, `scripts/replay.py`, `scripts/driver_view.py`, `scripts/export_replay.py`, `viewer/replay.html` |
| Controllers, simulation loop | Ryan | `racing_mpc/nmpc.py`, `racing_mpc/nmpc_dyn.py`, `racing_mpc/sim.py` |

To change a file you don't own, tell its owner first (or ask them to make the change). Shared files (`README.md`, `requirements.txt`) get short, focused edits.

## 4. Results are not committed, except the final ones

`results/` is git-ignored: run whatever you like there.

The report's frozen figures and tables go in `report/figures/` and `report/tables/` (copied by `make_report_figures.py --copy-to report`); `docs/figures/` holds only earlier provisional figures. Write down the exact command used to produce each figure.

## 5. Controller freeze on Dec 8

After the freeze, nothing that changes simulation results is merged without the whole team agreeing. Every fix so far has shifted the numbers. The report needs one consistent set.

## Useful commands

```bash
python scripts/run_demo.py --level map --terminal profile --vis 3 --rain    # one run + figure + replay file
python scripts/replay.py results/run_<...>.npz --lap 2                    # animate it (MP4)
python scripts/replay.py results/run_<...>.npz --frame 300                # one still frame, for debugging
python scripts/run_sweep.py --rain --vis 3 8 1e9 --jobs 4                 # the 36-run grid
```
