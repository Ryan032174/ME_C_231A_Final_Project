# 5-minute video: script and shot list

Record the screen with OBS (or Windows Game Bar, Win+Alt+R) and a voice-over. Every shot uses tools already in the repo. Times are targets; the total is 5:00.

| Time | Shot | What to show | Voice-over (say it in your own words) |
|---|---|---|---|
| 0:00–0:25 | Title + 3D replay, Oschersleben, oracle at 3 m | `viewer/replay.html`, scene "beliefs, Oschersleben, 3 m" | A racing car has to decide how fast to enter road it can't see yet. In rain and fog, how much is knowing the friction ahead worth? |
| 0:25–1:05 | Driver view with fog | `python scripts/driver_view.py results/final/runs/run_Oschersleben_dyn_map_profile_vis3m_rain.npz --compare results/final/runs/run_Oschersleben_dyn_onboard_profile_vis3m_rain.npz --out results/map_vs_onboard.mp4` | Visibility is the range of a road-surface sensor. Beyond it, each controller has a different belief: oracle, dry map, tire feel with a floor, and a Gaussian estimate. |
| 1:05–2:00 | Slides: the NMPC and the speed-profile terminal set | Equations from report Sec. 3; one picture of the 15 m horizon and the 40 m braking window | Spatial NMPC that minimises time over a 15 m horizon. Terminal set: only end the horizon at a speed from which a braking plan exists. Recursively feasible if braking friction never overestimates the truth. |
| 2:00–2:50 | 3D replay, map vs oracle vs onboard, same track and rain | Scene "beliefs", 3 m, a track where the map crashes | The dry map leaves the track at the rain, with or without the terminal set. Tire feel with a 0.4 floor finishes, a little slower. |
| 2:50–3:25 | Figure: lap-time gap per track (`results/final/figures/gap_vis3.png`) | Point at the DNFs and the onboard bars | Across six tracks: information decides safety, and conservatism costs a few tenths. |
| 3:25–3:55 | Zero visibility | Replay scene "visibility", 0 m vs 3 m | With only the tires, onboard still finishes every track. |
| 3:55–4:25 | Model mismatch + the mixture finding | `tables/mismatch.tex` as a slide | Tire and mass errors are fine; a 50 ms delay is not. A low friction estimate inside the tire model is a model error, not a margin. |
| 4:25–4:45 | LMPC | Replay scene "controllers" (LMPC vs NMPC) | LMPC learns a faster dry lap; rain breaks its same-every-lap assumption. |
| 4:45–5:00 | Conclusion | One slide | Put conservatism in the braking friction of the terminal set, not in the model. |

Renders: `python scripts/export_replay.py --all --runs results/final/runs` after the final rerun, then open `viewer/replay.html`. MP4s from `driver_view.py` go in `results/` (needs ffmpeg).

Upload to YouTube as unlisted and put the link in the report abstract (the `\todo` in `report.tex`).
